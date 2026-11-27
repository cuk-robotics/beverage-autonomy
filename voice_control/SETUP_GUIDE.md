# 세팅 가이드

이 폴더를 받은 사람이 처음부터 따라 하는 순서입니다. 폰에 대고 "말차 타 줘"라고 말하면 PC가 받아 적고, 로봇에 넘길 동작 목록으로 바꿉니다. 로봇이 없는 노트북에서도 음성 주문 흐름까지는 그대로 볼 수 있습니다.

| 하고 싶은 것 | 볼 곳 | 걸리는 시간 |
| --- | --- | --- |
| 내 PC에서 음성 인식만 시험 | [1절](#1-준비물), [2절](#2-로봇-없이-시험하기) | 10분쯤 (모델 내려받는 시간 포함) |
| 폰으로 열어서 말해 보기 | [3절](#3-폰에서-열기) | 5분 |
| 로봇 PC에 붙여 실제로 돌리기 | [5절](#5-로봇-pc에-붙이기) | 반나절 |
| 뭔가 안 될 때 | [6절](#6-자주-막히는-곳) | |

Windows 11에서 확인했습니다. 명령은 PowerShell 기준이고, 모두 이 폴더(`README.md`가 있는 곳)에서 실행합니다.

## 1. 준비물

| 항목 | 필요한 때 | 설치 |
| --- | --- | --- |
| Python 3.12 이상 | 항상 | [python.org](https://www.python.org/downloads/). 설치할 때 "Add python.exe to PATH"를 켭니다 |
| `faster-whisper` | 항상 | `pip install faster-whisper` |
| cloudflared | 폰으로 열 때 (방법 A) | `winget install Cloudflare.cloudflared` |
| Tailscale | 폰으로 열 때 (방법 B) | [tailscale.com/download](https://tailscale.com/download), PC와 폰 둘 다 |
| 로봇 저장소와 정책 | 실제 로봇을 움직일 때 | [5절](#5-로봇-pc에-붙이기) |

이 서버가 쓰는 외부 패키지는 `faster-whisper` 하나입니다. 나머지는 Python 표준 라이브러리입니다.

음성 인식은 이 PC에서 Whisper 모델로 돕니다. 키나 계정이 필요 없고 녹음이 PC 밖으로 나가지 않습니다.

- 모델은 서버를 처음 띄울 때 한 번 내려받습니다. 그때만 인터넷이 필요합니다.
- NVIDIA GPU에서 돌면 `large-v3`(약 3GB, 문장당 0.2~0.6초)를 씁니다.
- GPU에서 못 돌리면 서버가 알아서 CPU의 `small`(약 0.5GB, 문장당 1.3초쯤)로 내려갑니다. 따로 설정할 것은 없습니다. GPU 쪽 설치는 [faster-whisper 안내](https://github.com/SYSTRAN/faster-whisper#gpu)를 따릅니다.

## 2. 로봇 없이 시험하기

`--dry-run`은 로봇을 움직이지 않고, 로봇에 보낼 명령만 출력하면서 진행 상황을 흉내 냅니다. 로봇 저장소나 정책 파일이 없어도 됩니다.

```powershell
pip install faster-whisper
python -m beverage_voice phone --dry-run
```

처음에는 모델을 내려받느라 몇 분 걸립니다. 다 뜨면 이런 줄이 나옵니다.

```text
Loading the speech model (the first run downloads it)...
Tailscale not found: links below work on this PC only.
Demo page (keep private): http://127.0.0.1:8000/?token=...
Team page (keep private): http://127.0.0.1:8000/team?token=...
Heard-speech log page (keep private): http://127.0.0.1:8000/log?token=...
...
Speech: large-v3 on cuda
```

마지막의 `Speech:` 줄이 음성 인식이 켜졌다는 뜻입니다. `small on cpu`로 나와도 정상입니다. `Voice is OFF`가 나오면 [6절](#6-자주-막히는-곳)을 봅니다.

이제 이 PC의 Chrome이나 Edge에서 해 봅니다.

1. `Demo page` 주소를 엽니다. 터미널에서 주소를 Ctrl+클릭하면 브라우저로 열립니다.
2. 마이크를 허용하고, 아래쪽 파란 버튼을 **한 번 누른 뒤** "말차 타 줘"라고 말합니다. 2초쯤 조용하면 저절로 보냅니다.
3. 화면에 들은 말과 단계(가루 붓기 → 물 붓기 → 머들러 넣기 → 머들러 꺼내기)가 지나가고 "말차 완성!"이 뜹니다.
4. 한 잔이 끝나면 "준비 중"이 되어 새 주문을 받지 않습니다. `Team page` 주소를 열어 **주문 받기**를 누르면 다시 받습니다.
5. `Heard-speech log page` 주소를 열어 두면, 들어온 말과 그 말로 정해진 주문이 최신순으로 쌓입니다.

서버는 터미널에서 Ctrl+C로 끕니다.

## 3. 폰에서 열기

폰 브라우저는 HTTPS 주소에서만 마이크를 허락합니다. 그래서 PC의 서버를 HTTPS로 내보내는 통로가 필요합니다. 둘 중 하나를 고릅니다.

| | A. `--tunnel` (cloudflared) | B. Tailscale Serve |
| --- | --- | --- |
| 폰에 깔 것 | 없음 | Tailscale 앱, PC와 같은 계정 |
| 누가 들어올 수 있나 | 주소와 토큰을 아는 **인터넷의 누구나** | 내 Tailscale 계정의 기기만 |
| 주소 | 서버를 띄울 때마다 바뀜 | 고정 |
| 맞는 경우 | 빠른 시험, 남의 폰 | 행사, 계속 쓰는 팀원 폰 |

### 방법 A: `--tunnel`

```powershell
winget install Cloudflare.cloudflared    # 처음 한 번. 설치 뒤 터미널을 새로 엽니다
python -m beverage_voice phone --dry-run --tunnel
```

시작 로그의 `Demo page` 줄이 `https://<무작위 이름>.trycloudflare.com/?token=...`으로 나옵니다. 이 주소를 폰으로 보냅니다.

- 폰에 보낼 주소는 `trycloudflare.com`이 들어간 줄입니다. `On this PC`로 시작하는 줄의 `127.0.0.1` 주소는 이 PC에서만 열립니다.
- 터미널에서 긴 주소를 복사하면 줄이 넘어가는 자리에서 잘리기 쉽습니다. 제일 확실한 방법은 이렇습니다: 터미널에서 주소를 Ctrl+클릭해 PC 브라우저로 열고, 그 페이지에서 우클릭 → **이 페이지의 QR 코드 만들기**(Chrome·Edge 기본 기능)를 누른 뒤 폰 카메라로 찍습니다.
- 인터넷 전체에 열리는 주소입니다. 시험이 끝나면 서버를 끄고, 토큰이 붙은 주소를 단체방이나 문서에 올리지 않습니다. 서버를 끄면 터널도 닫힙니다.
- 서버를 다시 띄우면 주소가 바뀌므로 폰에 새 주소를 다시 보내야 합니다.

### 방법 B: Tailscale Serve

PC와 폰에 Tailscale을 깔고 같은 계정으로 로그인한 뒤 PC에서 한 번 실행합니다.

```powershell
tailscale serve --bg 8000
python -m beverage_voice phone --dry-run
```

시작 로그의 `Demo page` 줄이 `https://<PC 이름>.<테일넷>.ts.net/?token=...`으로 나옵니다. HTTPS 인증서를 켜는 방법과 꺼졌을 때 대처는 [docs/setup.md 4절](docs/setup.md#4-tailscale로-폰에-열기)에 있습니다.

## 4. 화면 세 개

| 화면 | 주소 | 누가 쓰나 | 하는 일 |
| --- | --- | --- | --- |
| 사용자 화면 | `Demo page` | 주문하는 사람 | 버튼을 누르고 말하면 주문. 진행 단계 표시 |
| 팀 화면 | `Team page` | 운영하는 팀원 | 중지, 초기 위치, 주문 받기, 음료·동작 수동 실행, 재연동 |
| 인식 기록 | `Heard-speech log page` | 옆에 띄워 두는 모니터 | 들은 말과 인식된 주문을 최신순으로 표시 |

- 주소 끝의 `?token=...`이 열쇠입니다. 사용자 화면 토큰으로는 주문만 되고, 팀 화면 토큰으로는 로봇을 멈추고 움직일 수 있습니다. 두 주소 모두 필요한 사람에게만 줍니다.
- 지금 만드는 음료는 **말차**와 **커피**입니다. 아이스티는 학습 데이터가 없어 받지 않습니다.
- 버튼 사용법, 화면 색의 뜻, 로봇이 굳었을 때의 대처는 [docs/usage.md 1절](docs/usage.md#1-화면)에 있습니다.

토큰을 정해 두지 않으면 서버를 띄울 때마다 새로 만들어집니다. 고정하려면 `.env.example`을 `.env`로 복사해 `BEVERAGE_DEMO_TOKEN`과 `BEVERAGE_TEAM_TOKEN`을 채웁니다. `--tunnel`과 같이 쓸 토큰은 12자 이상이어야 합니다. 만드는 법은 [docs/setup.md 2절](docs/setup.md#2-설정-파일-env)에 있습니다.

## 5. 로봇 PC에 붙이기

로봇을 실제로 움직이는 PC에서 합니다. 로봇 제어는 [smolvla-bimanual-manipulation](https://github.com/cuk-robotics/smolvla-bimanual-manipulation)의 `scripts/run_robot.py`가 하고, 이 서버는 그 명령을 띄워 대화합니다.

| 순서 | 할 일 | 문서 |
| --- | --- | --- |
| 1 | 로봇 저장소가 `infer --validate-only`를 통과하는 상태인지 확인 | 로봇 저장소 안내 |
| 2 | 로봇 저장소와 beverage-autonomy에 패치 적용, 초기 자세 파일 복사 | [robot_side/README.md](robot_side/README.md) |
| 3 | `.env`에 로봇 저장소 위치와 토큰 | [docs/setup.md 2절](docs/setup.md#2-설정-파일-env) |
| 4 | `--dry-run` 없이 서버 띄우기 | 아래 명령 |
| 5 | 실물 확인 8단계와 행사 전 체크리스트 | [robot_side/README.md 4절](robot_side/README.md#4-실물에서-확인하는-순서), [docs/setup.md 5절](docs/setup.md#5-행사-전-확인) |

```powershell
python -m beverage_voice phone `
  --policy-path models/YOUR_PRETRAINED_MODEL `
  --dataset-root data/lerobot/YOUR_DATASET `
  --end-detector C:\path\to\beverage-autonomy\episode_end_detector\config.json
```

두 경로는 로봇 저장소 기준이고, 폰으로 열 때는 3절처럼 `--tunnel`을 붙이거나 Tailscale Serve를 켭니다. 서버는 뜨기 전에 로봇 쪽 설정을 모터 없이 한 번 점검하고, 실패하면 이유를 보여 주고 멈춥니다.

정책에 넘기는 문장은 아래 다섯 개뿐이고, 파인튜닝한 데이터셋의 `meta/tasks.parquet`와 글자 하나까지 같아야 합니다.

```text
Pour coffee powder from the red-lidded container into the cup.
Pour green tea latte powder from the green-lidded container into the cup.
Pour water into the cup.
Pick up the muddler and lower it into the cup.
Lift the muddler out of the cup and return it to its holder.
```

한 잔은 가루 → 물 → 머들러 넣기 → 머들러 꺼내기 순서로 돕니다. 다음 단계로 넘기는 것은 `--end-detector`이고, 단계별 상한 시간(가루 100초, 물 75초, 머들러 각 90초)은 detector가 울리지 않을 때의 안전장치입니다. 문장과 상한을 고칠 곳은 `beverage_voice/tasks.py` 한 군데입니다.

실물에서 먼저 확인할 것이 두 가지 있습니다.

- 패치에 든 detector 범위(`range.json`)는 예전 데이터로 만든 것입니다. 머들러 넣기가 끝나는 자세가 그 범위에 드는지는 확인되지 않았습니다. `muddler_insert` 하나를 detector와 함께 돌려 `"reason": "detector"`로 끝나는지 봅니다.
- 머들러 두 단계의 상한 90초는 예전 젓기 값을 물려받은 것입니다. 실제로 걸리는 시간을 재서 맞춥니다.

## 6. 자주 막히는 곳

| 증상 | 원인과 해결 |
| --- | --- |
| 폰에서 페이지가 안 뜬다 | 대부분 주소 문제입니다. `127.0.0.1` 주소를 보냈거나, 복사하다 잘렸거나, 서버를 다시 띄우기 전의 옛 주소입니다. 3절의 QR 방법으로 다시 엽니다. 그래도 안 되면 폰의 Wi-Fi를 끄고 LTE/5G로 열어 봅니다 |
| 폰에 `bad token`이 나온다 | 주소의 `?token=` 뒤가 잘렸거나, 서버를 다시 띄워 토큰이 바뀌었습니다. 새 주소로 엽니다 |
| `--tunnel needs cloudflared on PATH` | cloudflared가 없거나, 설치한 뒤 터미널을 새로 열지 않았습니다 |
| `both tokens must be at least 12 characters` | `--tunnel`은 짧은 토큰을 거절합니다. `.env`의 토큰을 12자 이상으로 바꾸거나 비워 둡니다 |
| `cloudflared did not open a tunnel` | 네트워크가 Cloudflare 터널을 막고 있습니다. 다른 네트워크(핫스팟)나 방법 B를 씁니다 |
| 시작 로그에 `Voice is OFF` | 그 줄에 이유가 나옵니다. 보통 `pip install faster-whisper`를 안 했거나, 처음 모델을 내려받을 인터넷이 없는 경우입니다. 서버는 떠 있고 팀 화면 버튼은 됩니다 |
| "마이크를 쓸 수 없어요" | 마이크 권한을 허용합니다. `http://` 주소(127.0.0.1 제외)에서는 브라우저가 마이크를 막으니 `https://` 주소로 엽니다 |
| 말을 끝냈는데 한참 뒤(15초)에 보낸다 | 주변 소음을 말소리로 치고 있습니다. `beverage_voice/web/demo.html`의 `LEVEL`을 올립니다. 급하면 버튼을 한 번 더 눌러 바로 보냅니다 |
| 말하는 중에 끊기거나 "말소리를 못 들었어요" | 목소리가 기준보다 작습니다. `LEVEL`을 내리거나 폰을 가까이 댑니다 |
| 버튼이 회색이고 "잠시 준비 중이에요" | 한 잔이 끝난 뒤의 정상 상태입니다. 팀 화면에서 **주문 받기**를 누릅니다 |
| "음료 이름을 못 알아들었어요" | 말차·커피가 아니거나 다르게 받아 적었습니다. 인식 기록 화면에서 들은 말을 보고, 자주 틀리는 표기는 `beverage_voice/tasks.py`의 `KEYWORDS`에 넣습니다 |
| 포트 오류로 서버가 안 뜬다 | 이미 떠 있는 서버가 있습니다. 그 터미널을 끄거나 `--port 8001`로 띄웁니다 |
| 로봇이 "멈추는 중"에서 안 넘어간다 | 20초 뒤 서버가 강제로 끝내고 초기 자세로 보냅니다. 그 뒤에도 오류면 팀 화면의 **재연동**을 누릅니다 |

`LEVEL`을 맞출 때는 듣는 중인 버튼의 빨간 점을 봅니다. 기준을 넘는 소리가 들리는 동안 점 둘레에 테가 생깁니다. 말을 안 할 때 테가 꺼지고 말할 때 켜지면 맞는 값입니다. `demo.html`은 고친 뒤 서버를 다시 띄울 필요 없이 페이지만 새로고침하면 됩니다. `tasks.py`를 고쳤으면 서버를 다시 띄웁니다.

## 7. 공유하고 운영할 때 지킬 것

- `.env`와 `runs.jsonl`은 넘기지 않습니다. `.env`에는 토큰이, `runs.jsonl`에는 들은 말과 실행 기록이 들어 있습니다. 둘 다 `.gitignore`에 있습니다.
- 토큰이 붙은 주소는 로봇을 움직이는 열쇠입니다. 화면 캡처나 문서에 남기지 않습니다.
- 소프트웨어 중지는 비상정지가 아닙니다. 물리 비상정지 담당을 따로 둡니다.
- 복귀와 초기 위치 이동에는 충돌 회피가 없습니다. 물체를 쥔 채 멈추면 떨어뜨릴 수 있습니다.

## 8. 확인된 것과 아닌 것

- 확인: 장치 없는 단위 검사 54개(`python -m unittest discover -s tests`), Windows 11 PC에서 `--dry-run`으로 음성 주문부터 완료까지, `--tunnel` 주소로 바깥에서 접속, 한 번 눌러 말하는 녹음의 자동 종료(Chromium).
- 미확인: 실물 로봇 동작과 성공률, 머들러 단계의 detector 종료, 아이폰 Safari에서의 녹음 자동 종료, 시끄러운 행사장에서의 인식률.

## 9. 더 읽을 문서

| 문서 | 내용 |
| --- | --- |
| [README.md](README.md) | 한눈에 보는 구조와 폴더 구성 |
| [docs/setup.md](docs/setup.md) | 로봇 PC 설치, `.env`, Tailscale, 행사 전 체크리스트 |
| [docs/usage.md](docs/usage.md) | 화면별 사용법, 음성 인식 방식, 옵션 전체, HTTP API, 한계 |
| [docs/protocol.md](docs/protocol.md) | 로봇 저장소와 주고받는 명령과 출력 형식 |
| [robot_side/README.md](robot_side/README.md) | 로봇 쪽 패치 적용, 초기 자세, 실물 확인 순서 |
| [AGENTS.md](AGENTS.md) | 코딩 에이전트에게 설치를 맡길 때 |
