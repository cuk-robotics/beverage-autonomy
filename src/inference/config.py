"""Validate rollout settings before loading weights or opening devices."""
import math

from src.common.io import project_path, read_json


def number(value, name, minimum=0, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < minimum or (positive and value == minimum):
        raise ValueError(f'{name} must be {">" if positive else ">="} {minimum}')
    return value


def load_config(path):
    config = read_json(project_path(path))
    model = config['model']
    if not isinstance(model['source'], str) or not model['source'].strip():
        raise ValueError('model.source must be a local directory or Hugging Face model URL/ID')
    if not isinstance(model.get('revision', 'main'), str) or not model.get('revision', 'main'):
        raise ValueError('model.revision must be a nonempty revision')
    if type(model.get('local_files_only', False)) is not bool:
        raise ValueError('model.local_files_only must be boolean')
    threshold = number(config['progress_threshold'], 'progress_threshold')
    if threshold >= 1:
        raise ValueError('progress_threshold must be less than 1 (0.95 = 95%)')
    number(config['transition_wait_seconds'], 'transition_wait_seconds')
    number(config['task_timeout_seconds'], 'task_timeout_seconds', positive=True)
    number(config['fps'], 'fps', positive=True)
    if config['fps'] > 120:
        raise ValueError('fps must not exceed 120')
    if type(config['return_to_initial_position']) is not bool:
        raise ValueError('return_to_initial_position must be boolean')
    snap = config['snap']
    if not isinstance(snap['joints'], list) or not snap['joints'] or len(set(snap['joints'])) != len(snap['joints']):
        raise ValueError('snap.joints must contain unique wrist joint names')
    valid = {f'{arm}_wrist_{axis}.pos' for arm in ('left', 'right') for axis in ('roll', 'flex')}
    if any(joint not in valid for joint in snap['joints']):
        raise ValueError('snap.joints must select left/right wrist_roll or wrist_flex')
    number(snap['angle_degrees'], 'snap.angle_degrees', positive=True)
    for name in ('move_seconds', 'settle_timeout_seconds'):
        number(snap[name], f'snap.{name}', positive=True)
    for name in ('pause_seconds', 'tolerance_degrees'):
        number(snap[name], f'snap.{name}')
    if type(snap['repetitions']) is not int or snap['repetitions'] < 1:
        raise ValueError('snap.repetitions must be a positive integer')
    return config


def load_hardware(config):
    path = project_path(config['hardware_config'])
    if not path.is_file():
        raise ValueError(f'Hardware config missing: {path}. Copy configs/inference/hardware.example.json and set ports, cameras and calibration.')
    hardware = read_json(path)
    if hardware['use_degrees'] is not True:
        raise ValueError('Wrist snap requires use_degrees=true, matching the trained policy units')
    names = hardware['joint_names']
    if len(names) != 12 or len(set(names)) != 12 or not set(config['snap']['joints']) <= set(names):
        raise ValueError('joint_names must contain the 12 trained joints and configured snap joints')
    for key in ('left_port', 'right_port', 'id'):
        if not isinstance(hardware[key], str) or not hardware[key].strip():
            raise ValueError(f'hardware.{key} must be configured')
    number(hardware['max_relative_target'], 'hardware.max_relative_target', positive=True)
    number(hardware['home_move_seconds'], 'hardware.home_move_seconds', positive=True)
    for joint, limits in hardware.get('joint_limits', {}).items():
        if joint not in names or len(limits) != 2:
            raise ValueError(f'Invalid joint_limits: {joint}')
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in limits) or limits[0] >= limits[1]:
            raise ValueError(f'Invalid joint_limits: {joint}')
    home = hardware.get('home_positions')
    if home is not None and (set(home) != set(names) or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in home.values())):
        raise ValueError('home_positions must specify all 12 finite joint positions')
    return hardware
