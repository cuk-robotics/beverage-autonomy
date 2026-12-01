"""Live terminal status for the rollout and voice entry points."""
import ast
import atexit
import json
import logging
import os
import shutil
import sys
import threading
import time
from functools import cached_property


FORWARD_LIMITS = 'BEVERAGE_FORWARD_JOINT_LIMITS'
LIMIT_WARNING = 'Relative goal position magnitude had to be clamped to be safe.'
CLEAR_LINE = '\r\x1b[2K'


def _supports_live_output(stdout, stderr):
    if not stdout.isatty() or not stderr.isatty() or os.environ.get('TERM') == 'dumb':
        return False
    if os.name != 'nt':
        return True
    import ctypes
    import msvcrt

    kernel = ctypes.windll.kernel32
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(stdout.fileno()))
    mode = ctypes.c_ulong()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    original = mode.value
    virtual_terminal_processing = 0x0004
    if original & virtual_terminal_processing:
        return True
    if not kernel.SetConsoleMode(handle, original | virtual_terminal_processing):
        return False
    atexit.register(kernel.SetConsoleMode, handle, original)
    return True


class ConsoleOutput:
    def __init__(self, stdout=None, stderr=None):
        self.stdout = sys.stdout if stdout is None else stdout
        self.stderr = sys.stderr if stderr is None else stderr
        self._lock = threading.Lock()
        self._active = self._drawn = self._dirty = False
        self._last_draw = 0.0
        self._task = ''
        self._progress = None
        self._limits = 0
        self._latest_limit = ''

    @cached_property
    def live(self):
        return _supports_live_output(self.stdout, self.stderr)

    def _lines(self):
        progress = '--' if self._progress is None else f'{self._progress:.2%}'
        label = f' {self._task}' if self._task else ''
        latest = f' | {self._latest_limit}' if self._latest_limit else ''
        return f'Progress{label}: {progress}', f'Joint limits: {self._limits}{latest}'

    def _erase(self):
        if self._drawn:
            self.stdout.write(CLEAR_LINE + '\x1b[1A' + CLEAR_LINE)
            self._drawn = False

    def _draw(self):
        self._erase()
        width = max(1, shutil.get_terminal_size().columns - 1)
        first, second = self._lines()
        self.stdout.write(CLEAR_LINE + first[:width] + '\n' + CLEAR_LINE + second[:width])
        self.stdout.flush()
        self._drawn = True
        self._dirty = False
        self._last_draw = time.monotonic()

    def _finish(self):
        if self._active:
            self._erase()
            self.stdout.write('\n'.join(self._lines()) + '\n')
            self.stdout.flush()
            self._active = self._dirty = False
            self._task = ''
            self._progress = None
            self._limits = 0
            self._latest_limit = ''
            self._last_draw = 0.0

    def observe(self, event):
        """Update the terminal only; callers still handle their own events."""
        if not self.live:
            return False
        kind = event.get('event')
        with self._lock:
            if kind == 'task_start':
                self._finish()
                self._active = True
                self._task = f"{event.get('index', '?')}/{event.get('total', '?')}"
            elif kind in ('task_end', 'done'):
                self._finish()
            elif kind == 'progress':
                if self._active:
                    if event['progress'] != self._progress:
                        self._progress = event['progress']
                        self._dirty = True
                    self._refresh()
                return True
            elif kind == 'joint_limit':
                self._active = True
                self._limits += 1
                self._latest_limit = event['detail']
                self._dirty = True
                self._refresh()
                return True
        return False

    def _refresh(self):
        if self._dirty and (not self._drawn or time.monotonic() - self._last_draw >= 0.1):
            self._draw()

    def message(self, *values, end='\n', file=None, flush=True):
        output = self.stdout if file is None else file
        with self._lock:
            if self.live:
                self._erase()
                if self._active and not end and values and not str(values[-1]).endswith('\n'):
                    end = '\n'
            print(*values, end=end, file=output, flush=flush or self.live)
            if self.live and self._active:
                self._draw()

    def event(self, event):
        if not self.observe(event):
            self.message('BEVERAGE ' + json.dumps(event, ensure_ascii=False, allow_nan=False))


console = ConsoleOutput()


def _limit_details(body):
    try:
        values = ast.literal_eval(body)
        return ', '.join(f"{joint} {info['original goal_pos']:.2f} -> {info['safe goal_pos']:.2f}"
                         for joint, info in values.items())
    except (AttributeError, KeyError, SyntaxError, TypeError, ValueError):
        return ' '.join(body.split())


class StatusLogHandler(logging.StreamHandler):
    """Summarize LeRobot limit warnings on the console or forward them to its parent."""
    def emit(self, record):
        try:
            message, _, body = record.getMessage().partition('\n')
            forward = os.environ.get(FORWARD_LIMITS) == '1'
            if record.levelno == logging.WARNING and message == LIMIT_WARNING and (console.live or forward):
                console.event({'event': 'joint_limit', 'detail': _limit_details(body)})
            elif console.live:
                console.message(self.format(record), file=self.stream)
            else:
                super().emit(record)
        except Exception:
            self.handleError(record)
