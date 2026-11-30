"""통합 main.py rollout 또는 외부 run_robot.py 호출과 상태 이벤트 전달.

options 이름은 로봇 저장소 teleoperation/cli.py와 같다. 한 번의 실행은 Session이 맡는다. plan은
(task 문장, 상한 초) 목록이고, Session이 infer 프로세스를 띄워 docs/voice.md 규격의 BEVERAGE 이벤트를
on_event로 올린다. 중지와 끼어들기도 Session이 받는다. mode="home"이면 infer 대신 `run_robot.py home`을
띄워 팔을 초기 자세로 보낸다.

기본 pipeline backend는 이 저장소의 결합 모델·진행률·손목 스냅 실행기를 호출한다.
외부 backend의 로봇 쪽 프로토콜은 둘이다.
  task_list  기본. 프로세스 하나가 리스트 전체를 돌고 stdin으로 stop / task를 받는다.
  single     옛 infer. task마다 프로세스를 새로 띄우고 이벤트는 여기서 만들어 낸다. 중지는 CTRL_BREAK
             (윈도우, 로봇 쪽 SIGBREAK 훅이 있어야 복귀 경로를 탄다) 또는 SIGINT. 끼어들기는 지금 프로세스를
             멈춘 뒤 새 프로세스를 띄우는 식이라 정책을 다시 올린다.
"""
import collections
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from src.common.console import FORWARD_LIMITS, console

from .tasks import MAX_MANUAL_DURATION_S

# 추론 중에 Hugging Face 서버에 접속하지 않게 한다. 로봇 저장소 docs/inference.md, infer_beverage.bat과 같은 설정.
# PYTHONUTF8과 PYTHONUNBUFFERED는 자식 출력을 줄 단위로 바로, 깨지지 않게 받으려는 것.
CHILD_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
# 켜져 있을 때만 붙이는 infer 플래그. 속성 이름이 그대로 옵션 이름이 된다 (no_target_limit -> --no-target-limit).
FORWARDED_FLAGS = ("validate_only", "no_target_limit", "return_to_initial_position")


EVENT_PREFIX = "BEVERAGE "
HOME_TASK = "home"         # 상태 표시용 이름. task 문장이 아니다
STOP_GRACE_S = 20.0        # stop 뒤 복귀(3초)와 연결 해제가 끝나기를 기다리는 시간. 넘기면 강제 종료
LOAD_ALLOWANCE_S = 240.0   # 정책 로딩·워밍업·장치 연결에 주는 여유. 실물에서 잰 값보다 넉넉하게


def infer_args(options, plan):
    """run_robot.py infer 인자 목록. 이름과 뜻은 로봇 cli 옵션과 같다.

    infer_extra는 이 실행기가 모르는 옵션(--rerun-port 등)이라 손대지 않고 맨 뒤에 붙인다.
    """
    if getattr(options, 'backend', 'external') == 'pipeline':
        args = ['rollout', '--config', str(options.pipeline_config), '--tasks',
                json.dumps([task for task, _ in plan], ensure_ascii=False)]
        if options.duration_s is not None or len(plan) == 1:
            args += ['--task-durations', json.dumps([seconds for _, seconds in plan])]
        if options.policy_path is not None:
            args += ['--policy-path', str(options.policy_path)]
        if options.fps is not None:
            args += ['--fps', str(options.fps)]
        if options.device is not None:
            args += ['--device', options.device]
        if options.return_to_initial_position is not None:
            args += ['--return-to-initial-position' if options.return_to_initial_position else '--no-return-to-initial-position']
        if options.validate_only:
            args += ['--validate-only']
        if options.dry_run:
            args += ['--simulate']
        return args
    args = ["infer", "--policy-path", str(options.policy_path), "--dataset-root", str(options.dataset_root),
            "--device", options.device]
    if options.wrist_fourcc:
        args += ["--wrist-fourcc", options.wrist_fourcc]
    if options.fps is not None:
        args += ["--fps", str(options.fps)]
    args += ["--" + name.replace("_", "-") for name in FORWARDED_FLAGS if getattr(options, name)]
    if options.robot_protocol == "task_list":
        args += ["--tasks", json.dumps([task for task, _ in plan], ensure_ascii=False),
                 "--task-durations", json.dumps([seconds for _, seconds in plan])]
        if options.end_detector:
            args += ["--end-detector", str(options.end_detector)]
    else:
        (task, seconds), = plan  # single 프로토콜은 task 하나씩만 띄운다
        args += ["--task", task, "--duration-s", str(seconds)]
    return args + list(options.infer_extra)


def launcher(options):
    if getattr(options, 'backend', 'external') == 'pipeline':
        return [options.python, str(Path(__file__).resolve().parents[3] / 'main.py')]
    return [options.python, str(Path(options.project_root) / "scripts" / "run_robot.py")]


def infer_command(options, plan):
    return [*launcher(options), *infer_args(options, plan)]


def prepare_model(options):
    """Download/cache policy files once at server startup, without loading weights."""
    command = [*launcher(options), 'prepare-model', '--config', str(options.pipeline_config)]
    if options.policy_path is not None:
        command += ['--policy-path', str(options.policy_path)]
    subprocess.run(command, cwd=options.project_root,
                   env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'}, check=True)


def home_command(options):
    """팔을 초기 자세로 보내는 로봇 쪽 모드. docs/voice.md "home"."""
    if getattr(options, 'backend', 'external') == 'pipeline':
        return [*launcher(options), 'rollout', '--config', str(options.pipeline_config), '--home',
                *(['--validate-only'] if options.validate_only else []),
                *(['--simulate'] if options.dry_run else [])]
    return [*launcher(options), "home", *(["--validate-only"] if options.validate_only else [])]


class Session:
    """실행 한 번. plan의 task들을 돌리고 이벤트를 on_event(dict)로 올린다.

    이벤트 이름과 뜻은 docs/voice.md의 stdout 규격과 같다. 끝나면 result에 done의 reason이 남는다
    (complete, timeout, stop, error). 모든 호출은 스레드 안전하다.
    """

    def __init__(self, options, plan, source, on_event, mode="infer"):
        self.options, self.plan, self.source, self.on_event, self.mode = options, list(plan), source, on_event, mode
        self.result = None
        self.forced = False  # stop을 안 들어 강제로 끝냈다. 복귀를 못 했으니 서버가 home을 따로 띄운다
        self.commands = []  # 띄운 명령들. 팀 화면과 dry-run 출력용
        self.stderr_tail = collections.deque(maxlen=40)  # 자식 stderr 마지막 줄들. 실패 원인을 팀 화면에 보여 준다
        self._proc = None
        self._stop = threading.Event()
        self._manual = None  # 끼어든 (task, 상한). 프로세스를 띄우기 전에 들어오면 띄운 뒤 전달한다
        self._robot_done = None  # 로봇이 보낸 done. 프로세스가 끝날 때까지 쥐고 있다
        self._extra_budget = 0.0  # 끼어들기마다 늘어나는 watchdog 여유
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._guarded_run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    @property
    def alive(self):
        # done을 올렸으면 자식은 이미 끝났다. 스레드가 마무리하는 짧은 틈에 버튼이 눌려도 끝난 세션으로 본다
        return self._thread.is_alive() and self.result is None

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return self.result

    def stop(self):
        """지금 task를 끝내고 정상 종료 경로로. 로봇 쪽이 복귀와 연결 해제를 한다."""
        self._stop.set()
        with self._lock:
            proc = self._proc
        if proc is not None:  # 아직 안 떴으면 _launch가 띄운 뒤에 전한다
            self._send_stop(proc)

    def preempt(self, task, seconds):
        """사람이 넣은 명령. 지금 task를 끝내고 남은 리스트를 버린 뒤 이 문장 하나만 돈다. home 세션은 못 받는다."""
        if self.mode != "infer" or self._robot_done is not None:  # 로봇이 done을 냈으면 stdin을 더 읽지 않는다
            return False
        with self._lock:
            proc = self._proc
            self._manual = (task, seconds)
            self._extra_budget += seconds + STOP_GRACE_S  # 수동 task와 그 앞의 복귀 시간만큼 watchdog을 늦춘다
        if proc is not None:
            if self.options.robot_protocol == "task_list":
                self._write(proc, f"task {seconds:g} {task}")
            else:
                self._interrupt(proc)
        return True

    # -- 내부 --------------------------------------------------------------

    def _emit(self, event):
        if self.result is not None:  # 끝난 세션에 뒤늦게 읽힌 줄. 상태를 다시 "진행 중"으로 돌리지 않는다
            return
        # Publish completion after the UI callback has finalized the old job;
        # otherwise another request can start a new job before that callback.
        try:
            self.on_event(event)
        finally:
            if event.get("event") == "done":
                self.result = event.get("reason", "error")

    def _guarded_run(self):
        try:
            self._run()
        except Exception as error:  # 스레드 안에서 조용히 죽지 않게. 원인은 done 이벤트로 올린다
            self._emit({"event": "done", "reason": "error", "message": f"{type(error).__name__}: {error}"})

    def _run(self):
        if self.mode == "home":
            self._run_home()
        elif self.options.robot_protocol == "task_list":
            self._run_task_list()
        else:
            self._run_single()

    def _run_task_list(self):
        command = infer_command(self.options, self.plan)
        if getattr(self.options, 'backend', 'external') == 'pipeline':
            command += ['--source', self.source]
        proc = self._launch(command, self.plan)
        code = self._pump(proc)
        done, self._robot_done = self._robot_done, None
        if done is not None:  # 로봇은 done 뒤에 복귀와 연결 해제를 한다. 그게 끝나 프로세스가 나간 지금 알린다
            if code == 0:
                self._emit(done)
            else:
                self._emit({"event": "done", "reason": "error", "message": self._tail(code, done)})
        elif self.result is None:  # done 이벤트 없이 끝났다
            if self.options.validate_only and code == 0:
                self._emit({"event": "done", "reason": "complete"})
            else:
                reason = "stop" if self._stop.is_set() else "error"
                self._emit({"event": "done", "reason": reason, "message": self._tail(code)})

    def _run_single(self):
        plan, source, index, total = list(self.plan), self.source, 0, len(self.plan)
        outcome = "complete"
        self._emit({"event": "ready"})  # 연결 시점을 알 길이 없어 미리 낸다. 로딩 중에도 화면은 "시작" 쪽으로 보인다
        while plan and not self._stop.is_set():
            task, seconds = plan.pop(0)
            index += 1
            self._emit({"event": "task_start", "index": index, "total": total, "task": task, "source": source})
            started = time.perf_counter()
            proc = self._launch(infer_command(self.options, [(task, seconds)]), [(task, seconds)])
            code = self._pump(proc)
            with self._lock:
                manual, self._manual = self._manual, None
            if self._stop.is_set():
                reason = "stop"
            elif manual:
                reason = "preempted"
            elif code == 0:
                reason = "complete" if self.options.validate_only else "duration"
            else:
                reason = "error"
            self._emit({"event": "task_end", "index": index, "reason": reason,
                        "seconds": round(time.perf_counter() - started, 1)})
            if reason == "stop":
                outcome = "stop"
                break
            if reason == "error":
                self._emit({"event": "done", "reason": "error", "message": self._tail(code)})
                return
            if reason == "preempted":
                plan, source, index, total = [manual], "manual", 0, 1
        self._emit({"event": "done", "reason": outcome})

    def _run_home(self):
        """`run_robot.py home` 한 번. 이벤트는 여기서 만든다. 로봇 쪽은 종료 코드로만 답하면 된다."""
        if getattr(self.options, 'backend', 'external') == 'pipeline':
            proc = self._launch(home_command(self.options), [])
            code = self._pump(proc)
            done, self._robot_done = self._robot_done, None
            if code == 0 and done:
                self._emit(done)
            else:
                self._emit({'event': 'done', 'reason': 'error', 'message': self._tail(code, done)})
            return
        self._emit({"event": "ready"})
        self._emit({"event": "task_start", "index": 1, "total": 1, "task": HOME_TASK, "source": "home"})
        started = time.perf_counter()
        proc = self._launch(home_command(self.options), [])
        code = self._pump(proc)
        reason = "stop" if self._stop.is_set() else ("complete" if code == 0 else "error")
        self._emit({"event": "task_end", "index": 1, "reason": reason, "seconds": round(time.perf_counter() - started, 1)})
        if reason == "error":
            self._emit({"event": "done", "reason": "error", "message": self._tail(code)})
        else:
            self._emit({"event": "done", "reason": reason})

    def _launch(self, command, plan):
        self.commands.append(command)
        budget = LOAD_ALLOWANCE_S + sum(seconds for _, seconds in plan) + MAX_MANUAL_DURATION_S + STOP_GRACE_S
        if getattr(self.options, 'backend', 'external') == 'pipeline':
            config = json.loads(Path(self.options.pipeline_config).read_text(encoding='utf-8'))
            snap = config['snap']
            task_budget = (sum(seconds for _, seconds in plan) if self.options.duration_s is not None or len(plan) == 1
                           else len(plan) * config['completion']['task_timeout_seconds'])
            snap_budget = snap['repetitions'] * 3 * (snap['move_seconds'] + snap['pause_seconds'] + snap['settle_timeout_seconds'])
            budget = LOAD_ALLOWANCE_S + task_budget + len(plan) * config['completion']['grace_seconds'] + snap_budget + MAX_MANUAL_DURATION_S + STOP_GRACE_S
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0  # CTRL_BREAK을 이 자식에게만
        child_env = {**os.environ, **CHILD_ENV}
        if getattr(self.options, 'backend', 'external') == 'pipeline':
            if console.live:
                child_env[FORWARD_LIMITS] = '1'
            for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
                if key not in os.environ:
                    child_env.pop(key, None)
        proc = subprocess.Popen(command, cwd=self.options.project_root, env=child_env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True).start()
        threading.Thread(target=self._watchdog, args=(proc, budget), daemon=True).start()
        with self._lock:
            self._proc = proc
            stop_requested, manual = self._stop.is_set(), self._manual
        # 프로세스를 띄우기 전에 들어온 stop이나 끼어들기는 아직 전달할 곳이 없었다. 지금 전달한다.
        if stop_requested:
            self._send_stop(proc)
        elif manual is not None and self.mode == "infer":
            if self.options.robot_protocol == "task_list":
                self._write(proc, f"task {manual[1]:g} {manual[0]}")
            else:
                self._interrupt(proc)
        return proc

    def _send_stop(self, proc):
        """stop을 전하고, STOP_GRACE_S 안에 안 끝나면 강제로 끝낸다.

        로딩이나 장치 연결에서 굳은 프로세스는 stop을 읽지 못한다. 그대로 두면 화면이 "멈추는 중"에 갇혀
        PC 앞에 가서 프로세스를 죽여야 한다. 강제 종료는 복귀를 건너뛰니 정상 경로에 시간을 먼저 준다.
        건너뛴 복귀는 phone.py가 forced를 보고 home 모드로 대신한다.
        """
        if self.mode == "infer" and self.options.robot_protocol == "task_list":
            self._write(proc, "stop")
        else:
            self._interrupt(proc)
        threading.Thread(target=self._enforce_stop, args=(proc,), daemon=True).start()

    def _enforce_stop(self, proc):
        if not self._wait_exit(proc, STOP_GRACE_S):
            console.message("robot process did not stop; terminating (no return to initial position)", flush=True)
            self.stderr_tail.append(f"did not stop within {STOP_GRACE_S:g}s; terminated without returning to the initial position")
            self.forced = True
            proc.terminate()

    def _pump(self, proc):
        """자식이 끝나기를 기다린다. stdout은 _drain_stderr처럼 따로 읽는다.

        EOF를 기다리면 안 된다. infer가 띄운 Rerun 뷰어가 stdout을 물려받아, 창이 떠 있는 동안 EOF가 오지 않는다.
        """
        reader = threading.Thread(target=self._read_stdout, args=(proc,), daemon=True)
        reader.start()
        code = proc.wait()
        reader.join(2.0)  # 자식이 남긴 줄은 이미 파이프에 있다. 다 읽을 시간만 준다
        with self._lock:
            self._proc = None
        try:
            proc.stdin.close()
        except OSError:
            pass
        return code

    def _read_stdout(self, proc):
        """BEVERAGE 줄은 이벤트로 올리고 나머지는 콘솔에 그대로 찍는다."""
        for line in proc.stdout:
            if line.startswith(EVENT_PREFIX):
                try:
                    event = json.loads(line[len(EVENT_PREFIX):])
                except ValueError:
                    console.message(line, end="", flush=True)
                    continue
                if event.get("event") == "done":
                    event.setdefault("message", "")
                    self._robot_done = event  # 프로세스가 끝난 뒤에 올린다. 그때까지는 장치를 쥐고 있다
                    continue
                self._emit(event)
            else:
                if line.startswith("WARNING"):  # 로봇은 "WARNING: not in .../tasks.parquet"를 stdout에 찍는다. 팀 화면에도 남긴다
                    self.stderr_tail.append(line.rstrip("\n"))
                console.message(line, end="", flush=True)
        proc.stdout.close()

    def _drain_stderr(self, proc):
        for line in proc.stderr:
            self.stderr_tail.append(line.rstrip("\n"))
            console.message(line, end="", file=sys.stderr, flush=True)  # 로봇 쪽 로그는 콘솔에서도 계속 보이게
        proc.stderr.close()

    def _watchdog(self, proc, budget):
        """자식이 상한을 한참 넘겨도 안 끝나면 stop을 보낸다. 그래도 안 끝나면 _enforce_stop이 강제 종료한다."""
        started = time.monotonic()
        while (left := budget + self._extra_budget - (time.monotonic() - started)) > 0:
            if self._wait_exit(proc, min(left, 5.0)):
                return
        if proc.poll() is not None:
            return
        console.message(f"robot process exceeded {budget:.0f}s; sending stop", flush=True)
        self.stop()

    @staticmethod
    def _wait_exit(proc, seconds):
        try:
            proc.wait(timeout=seconds)
            return True
        except subprocess.TimeoutExpired:
            return False

    @staticmethod
    def _write(proc, line):
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):  # 이미 끝난 프로세스
            pass

    @staticmethod
    def _interrupt(proc):
        """Ctrl+C와 같은 경로로 끝내 달라는 신호. 윈도우는 CTRL_BREAK, 그 밖에는 SIGINT."""
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
        except (OSError, ValueError):
            pass

    def _tail(self, code, done=None):
        lines = list(self.stderr_tail)[-12:]
        head = f"robot process exited with code {code}" if code not in (None, 0) else "robot process ended without a done event"
        if done and done.get("message"):
            lines.insert(0, head)
            head = done["message"]
        return head + ("\n" + "\n".join(lines) if lines else "")


class DryRunSession(Session):
    """로봇 없이 흐름만 본다. 명령을 출력하고 task마다 잠깐 기다린 뒤 끝난 것처럼 이벤트를 낸다."""

    task_seconds = 0.5  # task 하나가 끝난 셈 치는 시간

    def _run(self):
        if self.mode == "home":
            command = home_command(self.options)
            self.commands.append(command)
            console.message("  " + subprocess.list2cmdline(command), flush=True)
            plan = [(HOME_TASK, 0.0)]
        else:
            plan = list(self.plan)
            commands = [plan] if self.options.robot_protocol == "task_list" else [[step] for step in plan]
            for sub_plan in commands:
                command = infer_command(self.options, sub_plan)
                self.commands.append(command)
                console.message("  " + subprocess.list2cmdline(command), flush=True)
            if self.options.validate_only:
                self._emit({"event": "done", "reason": "complete"})
                return
        source, index, total = self.source, 0, len(plan)
        self._emit({"event": "ready"})
        outcome = "complete"
        while plan and not self._stop.is_set():
            task, _ = plan.pop(0)
            index += 1
            self._emit({"event": "task_start", "index": index, "total": total, "task": task, "source": source})
            started = time.perf_counter()
            reason = "detector" if self.mode == "infer" else "complete"
            while time.perf_counter() - started < self.task_seconds:
                with self._lock:
                    manual = self._manual
                if self._stop.is_set():
                    reason = "stop"
                    break
                if manual and self.mode == "infer":
                    reason = "preempted"
                    break
                time.sleep(0.02)
            self._emit({"event": "task_end", "index": index, "reason": reason,
                        "seconds": round(time.perf_counter() - started, 1)})
            if reason == "stop":
                outcome = "stop"
                break
            if reason == "preempted":
                with self._lock:
                    plan, self._manual = [self._manual], None
                source, index, total = "manual", 0, 1
        self._emit({"event": "done", "reason": outcome})


def launch(options, plan, source, on_event, mode="infer"):
    """plan을 돌리는 Session을 만들어 시작한다. --dry-run이면 로봇 없이 흉내만 낸다."""
    session_class = DryRunSession if options.dry_run and getattr(options, 'backend', 'external') == 'external' else Session
    return session_class(options, plan, source, on_event, mode).start()


def validate(options, plan, mode="infer"):
    """infer(또는 home)를 --validate-only로 한 번 돌려 본다. (결과, 자식 stderr 꼬리)를 돌려준다.

    가중치와 장치 없이 설정과 feature 계약만 보므로 수 초면 끝난다. 서버를 띄울 때 옵션 오타, 경로 오류,
    로봇 쪽이 아직 --tasks를 모르는 경우를 첫 주문 전에 잡으려는 것.
    """
    import copy
    checked = copy.copy(options)
    checked.validate_only = True
    checked.dry_run = False
    messages = []  # 로봇 저장소 경로가 틀려 프로세스를 못 띄우면 stderr가 비고 원인은 done 이벤트에만 있다
    session = Session(checked, plan, "check", lambda event: messages.append(event.get("message") or ""), mode).start()
    result = session.wait()
    return result, "\n".join(list(session.stderr_tail)[-12:] or filter(None, messages))
