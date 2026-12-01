"""phone 모드: 폰 브라우저에서 보낸 명령을 받아 infer를 부르는 작은 웹 서버.

화면은 둘이다. 시연용(/)은 관객 앞에서 쓰는 화면으로 음료 주문과 진행 상황만 있다. 팀용(/team)에는 수동
실행, 중지, 주문 받기, 실패 원인이 있다. 토큰도 따로 준다. 시연 토큰은 음료 주문(/command, /speak)과 /status만
되고, 팀 토큰은 /infer, /stop, /home, /resume, /debug까지 된다. 시연 화면 주소가 남의 눈에 띄어도 그 토큰으로는
로봇을 멈추거나 단계 하나를 골라 돌리지 못한다.

우선순위는 이렇다. 팀이 /infer로 넣은 명령이 가장 높다. 리스트가 도는 중이라도 지금 task를 끝내고 리스트를
버린 뒤 그 문장 하나만 돈다. 음료 주문은 로봇이 쉬고 있을 때(idle)만 받는다. 한 잔이 어떻게 끝났든 그 뒤는
hold로 들어가서, 팀이 작업대를 정리하고 "주문 받기"를 누르기 전까지 음료 주문을 받지 않는다.

음성은 PC가 받아 적는다(stt.py: 이 PC에서 도는 faster-whisper). 녹음이 PC 밖으로 나가지 않는다.

서버는 localhost에만 열린다. 폰에서는 `tailscale serve --bg 8000`이 내 테일넷 안에서만 HTTPS로 중계한
주소로 들어온다. 브라우저가 HTTPS 페이지에서만 마이크를 허락해서 Serve를 쓴다. 폰에 Tailscale을 못 까는
자리에서는 `--tunnel`이 cloudflared 빠른 터널로 인터넷에 연다. 그때는 토큰만이 자물쇠다.
"""
import collections
import json
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.common.console import console
from src.inference.metrics import InferenceStats

from .inference import HOME_TASK, STOP_GRACE_S, launch, validate
from .stt import TranscribeError, load_local, transcribe
from .tasks import (DEFAULT_DURATION_S, POWDER_TASKS, STT_PROMPT, TASK_NAMES, check_manual_duration, drink_tasks, drinks_in,
                    plan, resolve_task)

BASE = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"  # 요청마다 읽으니 HTML을 고치고 새로고침만 하면 된다
LOG_PATH = BASE.parents[1] / 'artifacts/logs/voice.jsonl'
PAGES = {"/": ("demo.html", "demo"), "/team": ("team.html", "team"), "/log": ("log.html", "team")}  # 경로: (파일, 필요한 권한)
ROLES = ("demo", "team")  # 뒤로 갈수록 권한이 크다. team은 demo가 할 수 있는 것을 다 한다
TEAM_PATHS = ("/infer", "/stop", "/resume", "/home", "/debug", "/check")
# 사용자 화면(demo.html)은 30초에 포기한다. 그 뒤에 나온 주문으로 로봇을 움직이지 않게 늦은 주문은 버린다.
# 5초는 폰에서 여기까지 오는 여유다.
ORDER_DEADLINE_S = 25
MAX_BODY = 10 * 1024 * 1024  # 주문 녹음은 수백 KB다. 이보다 크면 읽지 않고 거절한다
# cloudflared가 로그에 찍는 빠른 터널 주소. 실패 로그에 나오는 api.trycloudflare.com은 터널 주소가 아니라 뺀다
TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
MIN_PUBLIC_TOKEN = 12  # --tunnel은 인터넷에 열리니 짧은 토큰을 받지 않는다. 자동으로 만드는 토큰이 12자다
# /debug 설정 칸에 보여 줄 options. 로봇 저장소 위치는 뺐다.
DEBUG_OPTIONS = ("policy_path", "dataset_root", "duration_s", "device", "fps", "wrist_fourcc", "no_target_limit",
                 "return_to_initial_position", "validate_only", "dry_run", "stt_model", "stt_device",
                 "robot_protocol", "end_detector", "infer_extra", "backend", "pipeline_config")


def page_tasks():
    """팀 화면 수동 실행 목록. {단계 이름: [task 문장, 기본 상한 초]}"""
    return {name: [task, DEFAULT_DURATION_S[task]] for name, task in TASK_NAMES.items()}


class Server(ThreadingHTTPServer):
    """요청은 스레드마다 따로 받지만 로봇 작업은 한 번에 하나만 돌린다."""

    daemon_threads = True
    # 윈도우의 SO_REUSEADDR은 이미 쓰이는 포트에도 붙게 한다. 서버를 두 번 띄워도 오류가 없고 요청은 먼저 뜬 쪽이 받는다
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, options, tokens, voice_off=None):
        super().__init__(address, Handler)
        self.options, self.tokens = options, tokens  # tokens: {"demo": ..., "team": ...}
        self.voice_off = voice_off  # 음성 주문이 꺼진 이유 한 줄(패키지 없음, 모델 못 올림). 켜져 있으면 None
        self.lock = threading.Lock()
        self.check_lock = threading.Lock()  # 연동 점검은 한 번에 하나만
        self.last_check = None  # 마지막 /check 결과. 화면을 새로 열어도 보이게 /debug로 내보낸다
        self.session = None
        self.closing = False  # 서버를 끄는 중. 강제 종료 뒤의 자동 복귀를 새로 띄우지 않는다
        self.started_at = None
        self.home_from = None  # home을 누를 때의 phase. 주문을 받던 중이었으면 끝난 뒤 다시 받는다
        self.pending_home = False
        self.inference_stats = InferenceStats()
        self.events = collections.deque(maxlen=60)  # 팀 화면 최근 기록. 요청과 로봇 이벤트를 같이 쌓는다
        # /status가 그대로 내보내는 값. phase: idle(주문 받음) loading(로봇 준비 중) running stopping hold(정리 중)
        self.state = {"phase": "idle", "job": 0, "drink": None, "source": None, "heard": None, "plan": [],
                      "step": 0, "steps": 0, "task": None, "ready": False, "last": None,
                      "progress": None, "activity": None, "snap_cycle": 0, "snap_repetitions": 0,
                      "inference_stats": None, "dry_run": bool(getattr(options, 'dry_run', False))}

    # -- 권한과 기록 -------------------------------------------------------

    def role(self, token):
        """토큰에 맞는 권한 이름. 둘 다 아니면 None. compare_digest는 비교 시간이 일정해 응답 속도로 못 맞힌다."""
        for name in reversed(ROLES):
            if secrets.compare_digest((token or "").encode(), self.tokens[name].encode()):  # 바이트로 비교해야 한글 토큰도 된다
                return name
        return None

    def note(self, kind, **fields):
        self.events.append({"time": time.strftime("%H:%M:%S"), "kind": kind, **fields})

    def log(self, record):
        """실행 기록 한 줄. 평가 문서가 요구하는 성공·실패·개입 기록의 바탕이다. 성공 판정은 사람이 적는다."""
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}, ensure_ascii=False) + "\n")
        except OSError as error:
            console.message(f"run log failed: {error}", flush=True)

    # -- 작업 시작·중지 ----------------------------------------------------

    def refusal(self):
        """지금 주문을 못 받으면 (응답 코드, 본문), 받을 수 있으면 None."""
        if self.closing:
            return 503, {'code': 'closing', 'error': 'server is shutting down'}
        phase = self.state["phase"]
        if phase != "idle" or (self.session is not None and self.session.alive):  # 앞 세션이 장치를 놓기 전에는 안 받는다
            return 409, {"code": "hold" if phase == "hold" else "busy", "error": f"not accepting orders ({phase})"}
        return None

    def order(self, drink, heard):
        """음료 주문. 로봇이 쉬고 있을 때만 받는다. (응답 코드, 본문)을 돌려준다."""
        with self.lock:
            refused = self.refusal()
            if refused:
                return refused
            steps = plan(drink_tasks(drink), self.options.duration_s)
            self._begin(drink, "list", heard, steps)
        return 202, {"drink": drink, "tasks": [task for task, _ in steps], "started": True}

    def manual(self, task, seconds):
        """팀이 넣은 task 하나. 돌고 있는 작업이 있으면 끼어들어 리스트를 버리고 이 문장만 돈다.

        초기 위치로 가는 중이거나 멈추는 중이면 끼어들 수 없어 None을 돌려준다. 화면 상태는 로봇이
        task_start(source=manual)를 알릴 때 바뀐다. 미리 바꾸면 끊긴 리스트 task가 수동 실행으로 기록된다.
        """
        with self.lock:
            if self.closing:
                return None
            session = self.session
            running = session is not None and session.alive
            if running and (session.mode != "infer" or self.state["phase"] == "stopping"):
                return None
            if not running:
                self._begin(None, "manual", None, [(task, seconds)])
        if running and not session.preempt(task, seconds):  # 로봇이 이미 끝내는 중이라 명령을 더 받지 않는다
            return None
        return {"preempted": running}

    def home(self):
        """팔을 초기 자세로. 돌고 있으면 멈춘다(정상 종료 경로가 복귀를 한다). 쉬고 있으면 home 모드를 띄운다."""
        with self.lock:
            if self.closing:
                return 'stopping'
            session = self.session
            if session is not None and session.alive:
                if self.state["phase"] == "stopping":
                    return "stopping"
                if session.mode == "home":  # 이미 가는 중이다. 여기서 멈추면 복귀가 아니라 이동이 끊긴다
                    return "home"
                self.state["phase"] = "stopping"
                if getattr(self.options, 'backend', 'external') == 'pipeline':
                    self.pending_home = True
                action = "stop"
            else:
                self.home_from = self.state["phase"]
                self._begin(None, "home", None, [(HOME_TASK, 0.0)], mode="home")
                action = "home"
        if action == "stop":
            self.note("home", via="stop")
            session.stop()
        return action

    def _begin(self, drink, source, heard, steps, mode="infer"):
        """lock을 쥔 채 부른다."""
        self.state.update(phase="loading", job=self.state["job"] + 1, drink=drink, source=source, heard=heard,
                          plan=[task for task, _ in steps], step=0, steps=len(steps), task=None, ready=False, last=None,
                          progress=None, activity=None, snap_cycle=0, snap_repetitions=0, inference_stats=None)
        self.inference_stats = InferenceStats()
        self.started_at = time.time()
        self.note("start", drink=drink, source=source, tasks=len(steps))
        self.session = launch(self.options, steps, source, self._on_event, mode)

    def stop(self):
        """지금 작업을 정상 종료 경로로 멈춘다. 돌고 있는 작업이 없으면 False."""
        with self.lock:
            session = self.session
            if session is None or not session.alive:
                return False
            self.state["phase"] = "stopping"
        self.note("stop")
        session.stop()
        return True

    def resume(self):
        """hold를 풀고 다시 주문을 받는다. hold가 아니면 False."""
        with self.lock:
            if self.closing or self.state["phase"] != "hold":
                return False
            self.state["phase"] = "idle"
        self.note("resume")
        return True

    def _on_event(self, event):
        """Session 스레드가 올리는 BEVERAGE 이벤트. docs/voice.md의 stdout 규격."""
        kind = event.get("event")
        console.observe(event)
        if kind == 'joint_limit':
            return
        self.note("robot", **{k: v for k, v in event.items() if k != "message"})
        with self.lock:
            state = self.state
            if kind in ('snap_start', 'snap_progress', 'snap_end', 'completion_pending'):
                self.log({**event, 'job': state['job'], 'drink': state['drink'],
                          'source': state['source'], 'task': state['task']})
            if kind == "ready":
                state["ready"] = True
            elif kind == "task_start":
                if state["phase"] != "stopping":
                    state["phase"] = "running"
                source = event.get("source", state["source"])
                if source == "manual":
                    state.update(drink=None, heard=None, plan=[event.get("task")])
                state.update(step=event.get("index", 0), steps=event.get("total", state["steps"]),
                             task=event.get("task"), source=source, progress=None, activity='policy')
            elif kind == 'inference_stats':
                state['inference_stats'] = self.inference_stats.add(event)
            elif kind == 'progress':
                state['progress'] = event['progress']
            elif kind == 'completion_pending':
                state.update(activity='completion_pending', completion_grace_seconds=event['seconds'])
            elif kind == 'snap_start':
                state.update(activity='snap', snap_cycle=0, snap_repetitions=event['repetitions'])
            elif kind == 'snap_progress':
                state.update(snap_cycle=event['cycle'], snap_repetitions=event['repetitions'])
            elif kind == 'snap_end':
                state['activity'] = 'policy'
            elif kind == "task_end":
                self.log({"job": state["job"], "drink": state["drink"], "source": state["source"], "task": state["task"],
                          "reason": event.get("reason"), "seconds": event.get("seconds"), "heard": state["heard"]})
            elif kind == "done":
                elapsed = round(time.time() - self.started_at, 1) if self.started_at else None
                state["last"] = {"reason": event.get("reason", "error"), "drink": state["drink"],
                                 "source": state["source"], "seconds": elapsed, "message": event.get("message", "")}
                # 작업대 정리 전까지 주문을 받지 않는다. 주문을 받던 중에 누른 초기 위치 이동만 성공하면 다시 받는다
                homed = state["source"] == "home" and state["last"]["reason"] == "complete" and self.home_from == "idle"
                state.update(phase="idle" if homed else "hold", task=None, activity=None)
                self.log({"job": state["job"], "drink": state["drink"], "source": state["source"], "done": state["last"]})
                # stop을 안 들어 강제로 끝낸 로봇은 복귀를 못 했다. 죽은 프로세스 대신 home을 띄워 초기 자세로 보낸다.
                # 굳은 home을 다시 home으로 받지는 않는다. 복귀를 끈 실행(--no-return-to-initial-position)도 따른다.
                session = self.session
                go_home, self.pending_home = self.pending_home, False
                if (go_home and not self.closing and not session.forced
                        and state['last']['reason'] in ('stop', 'complete')):
                    self.home_from = 'hold'
                    self._begin(None, 'home', None, [(HOME_TASK, 0.0)], mode='home')
                if (session.forced and session.mode == "infer" and self.options.return_to_initial_position
                        and getattr(self.options, 'backend', 'external') != 'pipeline'
                        and not self.closing):
                    console.message("Robot was terminated without returning; moving to the initial position with home.", flush=True)
                    self.home_from = "hold"
                    self._begin(None, "home", None, [(HOME_TASK, 0.0)], mode="home")
        if kind == "done" and event.get("message"):
            console.message(event["message"], flush=True)

    def debug(self):
        options = self.options
        config = {name: getattr(options, name, None) for name in DEBUG_OPTIONS}
        config = {k: (str(v) if hasattr(v, "parts") else v) for k, v in config.items()}  # Path는 문자열로
        config["voice_off"] = self.voice_off
        session = self.session
        return {"config": config, "events": list(self.events), "check": self.last_check,
                "stderr_tail": list(session.stderr_tail) if session else [],
                "commands": [subprocess.list2cmdline(c) for c in session.commands] if session else []}


class Handler(BaseHTTPRequestHandler):
    """GET: / /team /log /status /debug. POST: /command /speak (주문), /infer /stop /resume /home /check (팀)."""

    def log_message(self, *args):  # 화면이 2초마다 /status를 물어서 기본 접속 로그를 두면 콘솔이 넘친다
        pass

    def reply(self, code, data, content_type="application/json; charset=utf-8"):
        payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def allowed(self, token, need):
        """토큰 권한이 need 이상이면 True. 아니면 403을 보내고 False."""
        role = self.server.role(token)
        if role is not None and ROLES.index(role) >= ROLES.index(need):
            return True
        self.reply(403, {"code": "token", "error": "bad token" if role is None else f"{need} token required"})
        return False

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path in PAGES:
            # 페이지는 폰에서 링크로 바로 여니 토큰을 주소에서 읽는다. 나머지 요청은 X-Token 헤더로 받는다.
            name, need = PAGES[path]
            if not self.allowed(dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("token"), need):
                return
            page = (WEB / name).read_text(encoding="utf-8").replace("__TASKS__", json.dumps(page_tasks(), ensure_ascii=False))
            self.reply(200, page.encode(), "text/html; charset=utf-8")
        elif path == "/status":
            if self.allowed(self.headers.get("X-Token"), "demo"):
                with self.server.lock:
                    state, started = dict(self.server.state), self.server.started_at
                state["accepting"] = state["phase"] == "idle"
                if started and state["phase"] in ("loading", "running", "stopping"):
                    state["elapsed"] = int(time.time() - started)  # 다른 기기에서는 콘솔이 안 보인다. 굳었는지를 이 숫자로 본다
                self.reply(200, state)
        elif path == "/debug":
            if self.allowed(self.headers.get("X-Token"), "team"):
                self.reply(200, self.server.debug())
        else:
            self.reply(404, {"error": "not found"})

    def answer(self, code, data, value):
        self.server.note("request", path=self.path, input=value, code=code,
                         result=data.get("error") or data.get("drink") or data.get("task") or "",
                         **({"tasks": data["tasks"]} if "tasks" in data else {}))  # 인식 기록 화면이 보여 준다
        self.reply(code, data)

    def do_POST(self):
        received = time.monotonic()
        if not self.allowed(self.headers.get("X-Token"), "team" if self.path in TEAM_PATHS else "demo"):
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            return self.answer(413, {"code": "too_large", "error": f"body must be 0-{MAX_BODY} bytes"}, "")
        body = self.rfile.read(length)
        if len(body) != length:  # 보내다 끊긴 요청. 받은 앞부분만으로 주문을 넣지 않는다
            return
        if self.path == "/stop":
            if self.server.stop():
                return self.answer(202, {"stopping": True}, "")
            return self.answer(409, {"code": "idle", "error": "nothing is running"}, "")
        if self.path == "/resume":
            if self.server.resume():
                return self.answer(202, {"accepting": True}, "")
            return self.answer(409, {"code": "not_hold", "error": "not on hold"}, "")
        if self.path == "/home":
            action = self.server.home()
            if action == "stopping":
                return self.answer(409, {"code": "stopping", "error": "already stopping"}, "")
            return self.answer(202, {"action": action, "started": True}, action)
        if self.path == "/check":  # 연동 점검을 다시 돌린다. infer --validate-only라 모터와 가중치는 건드리지 않는다
            server = self.server
            if server.session is not None and server.session.alive:
                return self.answer(409, {"code": "busy", "error": "robot is working; check after it finishes"}, "")
            if not server.check_lock.acquire(blocking=False):
                return self.answer(409, {"code": "busy", "error": "a check is already running"}, "")
            try:
                started = time.time()
                ok, output = infer_check(server.options)
            finally:
                server.check_lock.release()
            server.last_check = {"ok": ok, "time": time.strftime("%H:%M:%S"), "seconds": round(time.time() - started, 1),
                                 "dry_run": server.options.dry_run, "output": output}
            console.message(f"Team check: {'passed' if ok else 'FAILED'}", flush=True)
            return self.answer(200, server.last_check, "")
        # 수동 실행은 키워드 판정 없이 task와 duration_s만 받는다. 이름은 infer 옵션과 같고 task에는 단계 이름도 된다.
        # 학습 안 된 문장이나 --no-target-limit 같은 안전 제한 해제가 원격으로 넘어오면 곤란해서 그 밖의 값은 받지 않는다.
        if self.path == "/infer":
            try:
                request = json.loads(body)
                task = resolve_task(request["task"])
                duration_s = request.get("duration_s")
                seconds = DEFAULT_DURATION_S[task] if duration_s is None else check_manual_duration(duration_s)
                if self.server.options.duration_s and duration_s is None:
                    seconds = check_manual_duration(self.server.options.duration_s)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                return self.answer(400, {"code": "bad_request", "error": f"expected JSON {{task, duration_s?}}: {error}"},
                                   body[:200].decode("utf-8", "replace"))
            outcome = self.server.manual(task, seconds)
            if outcome is None:
                return self.answer(409, {"code": "busy", "error": "stopping or returning to the initial position; wait"}, task)
            console.message(f"Team manual: {task!r} {seconds:g}s preempted={outcome['preempted']}", flush=True)
            return self.answer(202, {"task": task, "duration_s": seconds, "started": True, **outcome}, task)
        if self.path == "/command":
            try:
                text = json.loads(body)["text"]
                if not isinstance(text, str):
                    raise TypeError("text must be a string")
            except (ValueError, KeyError, TypeError) as error:
                return self.answer(400, {"code": "bad_request", "error": f"expected JSON {{text}}: {error}"},
                                   body[:200].decode("utf-8", "replace"))
        elif self.path == "/speak":  # 본문이 녹음 파일 그대로다. 받아 적은 뒤에는 /command와 같은 길로 간다
            audio = f"{len(body)} bytes {self.headers.get('Content-Type', '')}"
            if self.server.voice_off:
                return self.answer(503, {"code": "voice_off", "error": self.server.voice_off}, audio)
            refused = self.server.refusal()  # 못 받을 주문은 받아 적기 전에 거절한다. 몇 초 기다리게 한 뒤 "바빠요"가 아니게
            if refused:
                return self.answer(*refused, audio)
            try:
                text = transcribe(body, STT_PROMPT)
            except TranscribeError as error:
                console.message(f"Transcription failed [{error.code}]: {error}", flush=True)
                return self.answer(502, {"code": error.code, "error": str(error)}, audio)
        else:
            return self.reply(404, {"error": "not found"})
        drinks = drinks_in(text)
        console.message(f"Phone: {text!r} -> {sorted(drinks)}", flush=True)
        if not drinks:
            return self.answer(400, {"code": "no_drink", "text": text, "error": "no drink keyword"}, text)
        if len(drinks) > 1:
            return self.answer(400, {"code": "ambiguous", "text": text, "error": "more than one drink"}, text)
        if time.monotonic() - received > ORDER_DEADLINE_S:
            return self.answer(504, {"code": "timeout", "text": text, "error": "too late to order"}, text)
        code, data = self.server.order(drinks.pop(), text)
        self.answer(code, {"text": text, **data}, text)


def tailscale_name():
    """이 PC의 테일스케일 이름(예: pc.tailnet.ts.net). 테일스케일이 없거나 꺼져 있으면 None.

    시작할 때 폰에서 열 링크를 찍어 주는 데만 쓴다. 실패해도 서버는 그대로 뜬다.
    """
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True,
                             encoding="utf-8", timeout=10, check=True).stdout
        return json.loads(out)["Self"]["DNSName"].rstrip(".") or None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None


def tailscale_serving(port):
    """tailscale serve가 이 포트를 중계하고 있으면 True, 모르면 None."""
    try:
        out = subprocess.run(["tailscale", "serve", "status"], capture_output=True, text=True,
                             encoding="utf-8", timeout=10).stdout
        return f":{port}" in out
    except (OSError, subprocess.SubprocessError):
        return None


def open_tunnel(target, command=("cloudflared", "tunnel", "--url"), wait_s=30):
    """cloudflared 빠른 터널로 target을 인터넷에 HTTPS로 연다. (프로세스, 공개 주소)를 돌려주고, 못 열면 SystemExit.

    계정이 필요 없고 주소는 띄울 때마다 바뀐다. 폰에 깔 것이 없는 대신 주소와 토큰을 아는 누구나 들어온다.
    """
    try:
        process = subprocess.Popen([*command, target], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    except OSError as error:
        raise SystemExit(f"--tunnel needs cloudflared on PATH ({error}). Install once: winget install Cloudflare.cloudflared")
    found, tail = queue.Queue(), collections.deque(maxlen=15)

    def read():  # 주소를 찾은 뒤에도 끝까지 읽는다. 안 읽으면 파이프가 차서 cloudflared가 멈춘다
        opened = False
        with process.stdout:
            for line in process.stdout:
                tail.append(line.rstrip())
                match = TUNNEL_URL.search(line)
                if match and not opened:
                    opened = True
                    found.put(match.group())
        found.put(None)
        if opened:  # 행사 중에 터널이 죽으면 폰 화면이 조용히 끊긴다. 콘솔에서라도 보이게
            console.message("Tunnel closed: the public address no longer works. Restart the server for a new one.", flush=True)

    threading.Thread(target=read, daemon=True).start()
    try:
        url = found.get(timeout=wait_s)
    except queue.Empty:
        url = None
    if url is None:
        process.terminate()
        raise SystemExit("cloudflared did not open a tunnel. Its last lines:\n" + "\n".join(tail))
    return process, url


def infer_check(options):
    """infer를 --validate-only로 한 번 돌려 본다. (통과 여부, 로봇 쪽 마지막 출력)을 돌려준다.

    서버를 띄울 때와 팀 화면의 연동 점검 버튼(/check)이 같이 쓴다.
    """
    if options.robot_protocol == "task_list":
        steps = plan(TASK_NAMES.values(), options.duration_s)  # 다섯 문장 전부. 로봇이 데이터셋에 없는 문장을 경고한다
    else:
        steps = plan([POWDER_TASKS["greentea"]], options.duration_s)
    result, tail = validate(options, steps)
    if result != "complete" and "unrecognized arguments: --tasks" in tail:  # 패치 전 로봇 저장소
        tail += "\nThe robot repo does not know --tasks yet: apply robot_side/*.patch, or run with --robot-protocol single."
    if result == "complete" and options.robot_protocol == "task_list" and getattr(options, 'backend', 'external') != 'pipeline':
        result, home_tail = validate(options, [], mode="home")  # configs/local/home.json 누락, 관절 이름 불일치
        tail = "\n".join(filter(None, (tail, home_tail)))
    return result == "complete", tail


def check_infer(options):
    """서버를 띄우기 전에 연동을 한 번 점검한다. 실패하면 SystemExit."""
    console.message("Checking infer and home with --validate-only (no motors, no weights)...", flush=True)
    ok, tail = infer_check(options)
    if not ok:
        raise SystemExit("--validate-only failed; fix this before serving. Last lines from the robot:\n" + tail)
    console.message("infer check passed." + ("\nRead this before taking orders:\n" + tail if "WARNING: not in" in tail else ""), flush=True)


def resolve_tokens(options):
    """토큰은 옵션, 환경 변수, 무작위 순서. 폰에 북마크해 두려면 환경 변수로 고정한다."""
    tokens = {"demo": options.token or os.environ.get("BEVERAGE_DEMO_TOKEN") or secrets.token_urlsafe(9),
              "team": options.team_token or os.environ.get("BEVERAGE_TEAM_TOKEN") or secrets.token_urlsafe(9)}
    if tokens["demo"] == tokens["team"]:
        raise SystemExit("demo and team tokens must differ; the demo link would otherwise allow stop and manual runs.")
    if options.tunnel and min(map(len, tokens.values())) < MIN_PUBLIC_TOKEN:
        raise SystemExit(f"--tunnel opens the pages to the internet: both tokens must be at least {MIN_PUBLIC_TOKEN} "
                         "characters. Leave them empty for random ones, or see docs/voice.md.")
    return tokens


def keep_console_printing():
    """윈도우 콘솔은 창을 클릭하면(빠른 편집) 선택을 풀 때까지 print가 멈춘다. 주문·중지·로봇 출력이 거기 걸리지 않게 끈다."""
    if os.name != "nt":
        return
    import ctypes
    import msvcrt
    try:
        fd = os.open("CONIN$", os.O_RDWR)
    except OSError:  # 콘솔 없이 떴다
        return
    handle, mode = ctypes.c_void_p(msvcrt.get_osfhandle(fd)), ctypes.c_uint()
    if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        # 0x80 EXTENDED_FLAGS 켬, 0x40 QUICK_EDIT와 0x10 MOUSE_INPUT 끔. MOUSE_INPUT만 남기면 Windows Terminal에서 드래그 선택이 안 된다
        ctypes.windll.kernel32.SetConsoleMode(handle, (mode.value | 0x80) & ~0x50)
    os.close(fd)


def _serve_phone(server, options, tokens):
    console.message("Loading the speech model (the first run downloads it)...", flush=True)
    try:  # 못 올려도 서버는 띄운다. 음성만 꺼지고 팀 화면 버튼은 그대로 된다
        options.stt_model, options.stt_device = load_local(options.stt_model, options.stt_device)
    except TranscribeError as error:
        server.voice_off = str(error)
    if not options.dry_run:
        check_infer(options)
        if getattr(options, 'backend', 'external') == 'pipeline' and not options.validate_only:
            from .inference import prepare_model
            prepare_model(options)
    tunnel = None
    if options.tunnel:  # 점검을 통과한 뒤에 연다. 못 띄울 서버를 인터넷에 먼저 내놓지 않는다
        tunnel, base = open_tunnel(f"http://{options.host}:{options.port}")
        console.message("Cloudflare tunnel: on. This is a PUBLIC internet address; the tokens are the only lock.", flush=True)
    elif options.host not in ("127.0.0.1", "localhost"):
        # 테일스케일 IP 같은 주소에 직접 연 경우. HTTP라 폰 브라우저가 마이크를 막고 버튼만 된다.
        base = f"http://{options.host}:{options.port}"
        console.message("Direct http bind: phone microphone stays blocked, buttons only.", flush=True)
    else:
        name = tailscale_name()
        base = f"https://{name}" if name else f"http://127.0.0.1:{options.port}"
        if name:
            serving = tailscale_serving(options.port)
            console.message("Tailscale serve: " + ("on" if serving else f"OFF, run once: tailscale serve --bg {options.port}"
                                          if serving is False else "unknown"), flush=True)
        else:
            console.message("Tailscale not found: links below work on this PC only.", flush=True)
    console.message(f"Demo page (keep private): {base}/?token={tokens['demo']}", flush=True)
    console.message(f"Team page (keep private): {base}/team?token={tokens['team']}", flush=True)
    console.message(f"Heard-speech log page (keep private): {base}/log?token={tokens['team']}", flush=True)
    local = f"http://127.0.0.1:{options.port}"
    if options.host in ("127.0.0.1", "localhost"):
        # 브라우저는 127.0.0.1을 안전한 주소로 보고 HTTP여도 마이크를 허락한다. Tailscale 없이 이 PC 마이크로 시험할 때
        console.message(f"On this PC, no Tailscale needed (microphone works): {local}/?token={tokens['demo']}", flush=True)
        console.message(f"On this PC, team page: {local}/team?token={tokens['team']}", flush=True)
        console.message(f"On this PC, heard-speech log page: {local}/log?token={tokens['team']}", flush=True)
    if server.voice_off:
        console.message(f"Voice is OFF: {server.voice_off}. Voice orders will answer 503; the team page buttons still work.", flush=True)
    else:
        console.message(f"Speech: {options.stt_model} on {options.stt_device}", flush=True)
    console.message(f"Robot protocol: {options.robot_protocol}; run log: {LOG_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.closing = True
        if server.stop():
            console.message("Stopping the robot before exit...", flush=True)
            server.session.wait(STOP_GRACE_S + 10)
        console.message("Stopped.", flush=True)
    finally:
        if tunnel:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait(timeout=5)


def run_phone(options):
    keep_console_printing()
    tokens = resolve_tokens(options)
    server = Server((options.host, options.port), options, tokens)
    try:
        _serve_phone(server, options, tokens)
    finally:
        server.closing = True
        try:
            if server.stop():
                server.session.wait(STOP_GRACE_S + 10)
        finally:
            server.server_close()
