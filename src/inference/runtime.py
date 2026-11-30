"""Subprocess endpoint for voice orders; stdout uses the BEVERAGE event protocol."""
import argparse
import json
import math
import queue
import signal
import sys
import threading

from src.common.console import console
from src.inference.config import load_config, load_hardware, number
from src.inference.controller import BeverageController, Stopped


def emit(event):
    console.event(event)


def task_sentences():
    # One source of truth shared with the voice order parser.
    from beverage_voice.tasks import TASK_NAMES
    return set(TASK_NAMES.values())


def prepare(argv=None):
    """Populate the policy cache before taking orders, without opening devices."""
    from src.common.model_source import resolve_policy_assets
    parser = argparse.ArgumentParser(description='Prepare the configured policy cache without robot access')
    parser.add_argument('--config', default='configs/inference/pipeline.json')
    parser.add_argument('--policy-path')
    options = parser.parse_args(argv)
    config = load_config(options.config)
    if options.policy_path:
        config['model'] = dict(config['model'], source=options.policy_path)
    root = resolve_policy_assets(config['model'])
    print(f'Policy files ready: {root}', flush=True)
    return 0


def run(argv=None):
    parser = argparse.ArgumentParser(description='Combined policy beverage pipeline')
    parser.add_argument('--config', default='configs/inference/pipeline.json')
    parser.add_argument('--tasks', type=json.loads, default=[])
    parser.add_argument('--task-durations', type=json.loads)
    parser.add_argument('--source', default='list', choices=['list', 'manual', 'check'])
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--home', action='store_true')
    parser.add_argument('--simulate', action='store_true', help='Use simulated robot and model; no device or weight access')
    parser.add_argument('--policy-path')
    parser.add_argument('--device', choices=['cuda', 'cpu'])
    parser.add_argument('--fps', type=float)
    parser.add_argument('--return-to-initial-position', action=argparse.BooleanOptionalAction, default=None)
    options = parser.parse_args(argv)
    config = load_config(options.config)
    if options.return_to_initial_position is not None:
        config['return_to_initial_position'] = options.return_to_initial_position
    if options.policy_path:
        config['model'] = dict(config['model'], source=options.policy_path)
    for option, key in [('device', 'device'), ('fps', 'fps')]:
        if getattr(options, option) is not None:
            config[key] = getattr(options, option)
    number(config['fps'], 'fps', positive=True)
    if config['fps'] > 120:
        raise ValueError('fps must not exceed 120')
    if options.simulate:
        from src.common.io import project_path, read_json
        hardware = read_json(project_path('configs/inference/hardware.example.json'))
        hardware['home_positions'] = dict.fromkeys(hardware['joint_names'], 0.0)
    else:
        hardware = load_hardware(config)
    from src.inference.adapters import LeRobotArm, PolicyPredictor, validate_assets
    if not options.simulate:
        validate_assets(config, hardware)
    allowed = task_sentences()
    if not isinstance(options.tasks, list) or any(not isinstance(task, str) or task not in allowed for task in options.tasks):
        raise ValueError('--tasks must contain trained task sentences')
    durations = options.task_durations
    if durations is None:
        durations = [config['completion']['task_timeout_seconds']] * len(options.tasks)
    if not isinstance(durations, list) or len(durations) != len(options.tasks):
        raise ValueError('--task-durations must match --tasks')
    for value in durations:
        number(value, 'task duration', positive=True)
    if options.home and hardware.get('home_positions') is None:
        raise ValueError('Configure hardware.home_positions before using home')
    if not options.home and not options.tasks:
        raise ValueError('Provide at least one task')
    if options.validate_only:
        print('Validated combined policy pipeline configuration (no weights or motors)', flush=True)
        emit({'event': 'done', 'reason': 'complete'})
        return 0

    commands = queue.Queue()
    def read_commands():
        for line in sys.stdin:
            line = line.strip()
            if line == 'stop':
                commands.put('stop')
            elif line.startswith('task '):
                try:
                    _, seconds, task = line.split(' ', 2)
                    seconds = float(seconds)
                    if task not in allowed or not math.isfinite(seconds) or not 0 < seconds <= 300:
                        raise ValueError('Invalid manual task')
                    commands.put((task, seconds))
                except ValueError:
                    commands.put('stop')
            elif line:
                commands.put('stop')
        # Loss of the controlling parent must not leave a robot running.
        commands.put('stop')
    stop_requested = threading.Event()
    def poll():
        if stop_requested.is_set():
            return 'stop'
        pending = []
        while True:
            try:
                pending.append(commands.get_nowait())
            except queue.Empty:
                break
        return 'stop' if 'stop' in pending else pending[-1] if pending else None
    def stop_signal(*_):
        stop_requested.set()
    signal.signal(signal.SIGINT, stop_signal)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, stop_signal)
    signal.signal(signal.SIGTERM, stop_signal)

    if options.simulate:
        from src.inference.simulation import SimulatedRobot, SimulatedPredictor
        robot = SimulatedRobot(hardware)
    else:
        robot = LeRobotArm(hardware)
    # Initialize camera dependencies before reading piped stdin on Windows.
    threading.Thread(target=read_commands, daemon=True).start()
    outcome = 'error'
    message = ''
    predictor = None
    try:
        predictor = None if options.home else (SimulatedPredictor(robot, config) if options.simulate else PolicyPredictor(config, hardware))
        if stop_requested.is_set() or 'stop' in list(commands.queue):
            raise Stopped()
        robot.connect()
        controller = BeverageController(config, robot, predictor, emit, poll)
        initial = controller.positions()
        emit({'event': 'ready'})
        if options.home:
            emit({'event': 'task_start', 'index': 1, 'total': 1, 'task': 'home', 'source': 'home'})
            controller.move(hardware['home_positions'], hardware['home_move_seconds'], 2, 5)
            outcome = 'complete'
            emit({'event': 'task_end', 'index': 1, 'reason': outcome})
        else:
            outcome = controller.run(list(zip(options.tasks, durations)), options.source)
            if config['return_to_initial_position'] and outcome == 'complete':
                controller.move(initial, hardware['home_move_seconds'], 2, 5)
    except Stopped:
        outcome = 'stop'
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
    finally:
        try:
            robot.disconnect()
        except Exception as error:
            outcome = 'error'
            detail = f'Disconnect failed: {error}'
            message = f'{message}\n{detail}' if message else detail
        if predictor is not None and hasattr(predictor, 'close'):
            try:
                predictor.close()
            except Exception as error:
                outcome = 'error'
                detail = f'Inference shutdown failed: {error}'
                message = f'{message}\n{detail}' if message else detail
    emit({'event': 'done', 'reason': outcome, 'message': message})
    return 1 if outcome == 'error' else 0
