"""음료별 task 문장, 상한 시간, 음성 키워드.

infer에 넘기는 값은 항상 task 문장 그 자체다(로봇 저장소 cli의 --task와 같다). 짧은 이름은 사람이
고르기 편하라고 둔 별칭이고 resolve_task()에서 바로 문장으로 바뀐다.
"""
import math
import re
import unicodedata

# 학습 데이터에 저장된 task 문장과 글자 하나까지 같아야 한다. 정책은 이 문장을 보고 무슨 동작을 할지 고른다.
# 원문은 로봇 저장소 docs/recording.md. 음료 키는 데이터셋 ID so101_powder_<음료>_... 에서 따왔다.
# 2026-11-27에 허깅페이스 masked 데이터셋 9개(so101_powder_masked_150, so101_water_masked_100, so101_muddler_insert/retrieve
# 7개)의 meta/tasks.parquet와 대조해 다섯 문장이 모두 같았다. 젓기는 한 문장에서 머들러 넣기와 꺼내기 두 문장으로
# 바뀌었고, 아이스티는 가루 데이터가 없어 뺐다.
# 다른 데이터셋으로 파인튜닝했다면 로봇 쪽 infer가 --dataset-root의 tasks.parquet에 없는 문장을 시작할 때 경고한다.
POWDER_TASKS = {
    "coffee": "Pour coffee powder from the red-lidded container into the cup.",
    "greentea": "Pour green tea latte powder from the green-lidded container into the cup.",
}
WATER_TASK = "Pour water into the cup."
MUDDLER_TASKS = {
    "insert": "Pick up the muddler and lower it into the cup.",
    "retrieve": "Lift the muddler out of the cup and return it to its holder.",
}

# 수동 실행에서 쓰는 단계 이름. 데이터셋 ID의 so101_<단계>_<음료>, so101_muddler_<동작> 순서를 따른다.
# 물과 머들러는 음료와 상관없이 문장이 같아 음료를 붙이지 않았다.
TASK_NAMES = {
    "powder_coffee": POWDER_TASKS["coffee"],
    "powder_greentea": POWDER_TASKS["greentea"],
    "water": WATER_TASK,
    "muddler_insert": MUDDLER_TASKS["insert"],
    "muddler_retrieve": MUDDLER_TASKS["retrieve"],
}

# task별 상한 초. 단계는 end detector가 넘기고, 이 값은 detector가 울리지 않을 때의 안전장치다.
# 가루와 물은 수집 평균(가루 약 46초, 물 37초)의 두 배쯤이다. 머들러 두 문장은 옛 젓기 상한을 그대로 물려받은
# 값이라 실물에서 잰 값으로 다시 맞춘다.
DEFAULT_DURATION_S = {
    **{task: 100.0 for task in POWDER_TASKS.values()},
    WATER_TASK: 75.0,
    **{task: 90.0 for task in MUDDLER_TASKS.values()},
}
MAX_MANUAL_DURATION_S = 300.0  # 수동 실행 시간 상한

# 소문자로 바꾸고 공백과 문장부호를 지운 뒤 포함 여부로 본다. "말 차", "Coffee."도 잡힌다.
# 전사가 영어로 적는 경우와 자주 틀리는 표기를 같이 넣었다. "카페"는 일상어라 잡담에 반응해서 뺐다.
KEYWORDS = {
    "말차": "greentea", "맛차": "greentea", "말챠": "greentea", "마차": "greentea", "녹차": "greentea",
    "그린티": "greentea", "matcha": "greentea", "macha": "greentea", "greentea": "greentea",
    "커피": "coffee", "코피": "coffee", "꺼피": "coffee", "커삐": "coffee", "아메리카노": "coffee",
    "coffee": "coffee", "coffe": "coffee", "cofee": "coffee",
}
# 위 표기에 없는 말을 잡는 유사 판정 대상. 글자 수가 같은 구간을 자모로 풀어 한 자모 차이까지 받는다.
# 첫 자음은 같아야 한다. "알차게"가 말차로, "발차"가 말차로 잡히지 않게 하려는 것이다.
FUZZY_KEYWORDS = {"말차": "greentea", "녹차": "greentea", "그린티": "greentea", "커피": "coffee"}
FUZZY_MAX_EDITS = 1
# 유사 판정 전에 가리는 말. "녹초"는 한 자모 차이지만 실제 낱말이다. 아이스티는 이제 안 만드는 음료인데,
# 가리지 않으면 "정말 아이스티"의 "말아"가 말차로 잡혀 엉뚱한 음료가 나간다.
FUZZY_IGNORE = ("녹초", "아이스티", "아이스tea", "아이스t", "아이스띠", "아이스디", "icetea", "icedtea")
# 전사 API에 미리 알려 주는 낱말. 모델이 처음부터 이 표기로 적을 가능성이 높아진다.
# 낱말만 둔다. Whisper는 prompt를 "앞선 전사"로 받아서, 녹음이 짧거나 조용하면 prompt를 그대로 따라 적는다.
# 예문("말차 타 줘, 커피 주세요")을 넣었더니 뭘 말해도 그 예문이 들은 말로 나왔다.
STT_PROMPT = "말차, 커피"


def _flat(text):
    return re.sub(r"[\W_]+", "", text.lower())


def _jamo(syllables):
    return unicodedata.normalize("NFD", syllables)  # 한글 음절을 초성·중성·종성으로 푼다


def _edits(a, b):
    """편집 거리. 짧은 문자열만 비교하니 단순한 표로 충분하다."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _sounds_like(flat, keyword):
    target = _jamo(keyword)
    for start in range(len(flat) - len(keyword) + 1):
        window = _jamo(flat[start:start + len(keyword)])
        if window[0] == target[0] and _edits(window, target) <= FUZZY_MAX_EDITS:
            return True
    return False


def drinks_in(text):
    """문장에 나온 음료 키 집합. 정확한 표기와 발음이 비슷한 말을 함께 센다.

    둘을 같이 세야 "커피 말고 말자"(말차를 잘못 적음)가 커피 한 잔이 아니라 두 음료로 잡혀 거절된다.
    """
    flat = _flat(text)
    exact = {drink for keyword, drink in KEYWORDS.items() if keyword in flat}
    for word in (*KEYWORDS, *FUZZY_IGNORE):  # 이미 센 표기와 안 만드는 음료는 가린다. "정말 아이스티"의 "말아"가 말차로 잡히지 않게
        flat = flat.replace(word, " ")  # 빈칸이어야 양옆 글자가 붙어 새 낱말이 되지 않는다
    return exact | {drink for keyword, drink in FUZZY_KEYWORDS.items() if _sounds_like(flat, keyword)}


def match_drink(text):
    """문장에 나온 음료 하나를 돌려준다. 음료가 없거나 두 개 이상이면 None.

    "커피 말고 말차"처럼 둘이 같이 들리면 뭘 원하는지 확실하지 않으니 아무것도 하지 않는다.
    """
    drinks = drinks_in(text)
    return drinks.pop() if len(drinks) == 1 else None


def drink_tasks(drink):
    """음료 하나를 만드는 task 문장 목록. 가루, 물, 머들러 넣기, 머들러 꺼내기 순서.

    beverage-autonomy의 EpisodeEndDetector.start_episode(instructions)에 그대로 넘길 수 있는 형태다.
    """
    return [POWDER_TASKS[drink], WATER_TASK, *MUDDLER_TASKS.values()]


def resolve_task(value):
    """단계 이름이나 task 문장을 받아 학습된 task 문장으로 돌려준다. 둘 다 아니면 ValueError.

    학습한 문장만 받는다. 아무 문장이나 넘기면 정책이 본 적 없는 동작을 할 위험이 있다.
    """
    task = TASK_NAMES.get(value, value)
    if task not in DEFAULT_DURATION_S:
        raise ValueError(f"unknown task {value!r}; choose one of {', '.join(TASK_NAMES)}")
    return task


def check_manual_duration(duration_s):
    """수동 실행 시간을 float로 돌려준다. 1~300초 밖이거나 숫자가 아니면 ValueError."""
    if isinstance(duration_s, bool):
        raise ValueError('duration_s must be a number, not boolean')
    duration_s = float(duration_s)
    if not (math.isfinite(duration_s) and 1 <= duration_s <= MAX_MANUAL_DURATION_S):
        raise ValueError(f"duration_s must be 1-{MAX_MANUAL_DURATION_S:g} s")
    return duration_s


def plan(tasks, duration_s=None):
    """task 문장 목록을 (문장, 상한 초) 목록으로. duration_s를 주면 모든 문장에 그 값을 쓴다."""
    return [(task, float(duration_s) if duration_s else DEFAULT_DURATION_S[task]) for task in tasks]
