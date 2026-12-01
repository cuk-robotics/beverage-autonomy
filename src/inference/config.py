"""Validate rollout settings before loading weights or opening devices."""
import math

from src.common.io import project_path, read_json

JOINT_NAMES = [f'{arm}_{joint}.pos' for arm in ('left', 'right') for joint in
               ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')]


def number(value, name, minimum=0, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < minimum or (positive and value == minimum):
        raise ValueError(f'{name} must be {">" if positive else ">="} {minimum}')
    return value


def load_config(path):
    config = read_json(project_path(path))
    for section in ('model', 'inference', 'completion', 'snap'):
        if not isinstance(config.get(section), dict):
            raise ValueError(f'{section} must be a settings object')
    model = config['model']
    if not isinstance(model['source'], str) or not model['source'].strip():
        raise ValueError('model.source must be a local directory or Hugging Face model URL/ID')
    if not isinstance(model.get('revision', 'main'), str) or not model.get('revision', 'main'):
        raise ValueError('model.revision must be a nonempty revision')
    if type(model.get('local_files_only', False)) is not bool:
        raise ValueError('model.local_files_only must be boolean')
    from src.inference.async_predictor import AGGREGATE_WEIGHTS
    if type(config['inference'].get('actions_per_chunk')) is not int or config['inference']['actions_per_chunk'] < 1:
        raise ValueError('actions_per_chunk must be a positive integer')
    if number(config['inference']['chunk_size_threshold'], 'chunk_size_threshold') > 1:
        raise ValueError('chunk_size_threshold must be within [0, 1]')
    if not isinstance(config['inference']['aggregate_fn_name'], str) or config['inference']['aggregate_fn_name'] not in AGGREGATE_WEIGHTS:
        raise ValueError('Unsupported aggregate_fn_name')
    if number(config['inference']['new_action_weight'], 'inference.new_action_weight') > 1:
        raise ValueError('inference.new_action_weight must be within [0, 1]')
    threshold = number(config['completion']['progress_threshold'], 'completion.progress_threshold')
    if threshold >= 1:
        raise ValueError('progress_threshold must be less than 1 (0.95 = 95%)')
    number(config['completion']['grace_seconds'], 'completion.grace_seconds', positive=True)
    number(config['completion']['task_timeout_seconds'], 'completion.task_timeout_seconds', positive=True)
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
    return validate_hardware(read_json(path))


def validate_hardware(hardware):
    if hardware['use_degrees'] is not True:
        raise ValueError('Wrist snap requires use_degrees=true, matching the trained policy units')
    names = hardware['joint_names']
    if names != JOINT_NAMES:
        raise ValueError('joint_names must match the trained left-arm then right-arm joint order in hardware.example.json')
    for key in ('left_port', 'right_port', 'id'):
        if not isinstance(hardware[key], str) or not hardware[key].strip():
            raise ValueError(f'hardware.{key} must be configured')
    target_limit = hardware['max_relative_target']
    if isinstance(target_limit, dict):
        if set(target_limit) != {'left', 'right'}:
            raise ValueError('hardware.max_relative_target must specify the left and right arms')
        for side, limits in target_limit.items():
            joints = {name.removeprefix(f'{side}_').removesuffix('.pos')
                      for name in names if name.startswith(f'{side}_')}
            if not isinstance(limits, dict) or set(limits) != joints:
                raise ValueError(f'hardware.max_relative_target.{side} must specify all six joints')
            for joint, maximum in limits.items():
                limits[joint] = float(number(maximum, f'hardware.max_relative_target.{side}.{joint}', positive=True))
    else:
        hardware['max_relative_target'] = float(number(
            target_limit, 'hardware.max_relative_target', positive=True))
    number(hardware['home_move_seconds'], 'hardware.home_move_seconds', positive=True)
    cameras = hardware.get('cameras')
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError('hardware.cameras must be configured')
    for name, camera in cameras.items():
        if camera.get('color_mode', 'rgb') != 'rgb':
            raise ValueError(f'{name}: model observations require RGB camera output')
        for key in ('width', 'height'):
            if type(camera.get(key)) is not int or camera[key] <= 0:
                raise ValueError(f'{name}.{key} must be a positive integer')
        number(camera.get('fps'), f'{name}.fps', positive=True)
        if 'index_or_path' not in camera:
            raise ValueError(f'{name}.index_or_path must be configured')
    for joint, limits in hardware.get('joint_limits', {}).items():
        if joint not in names or len(limits) != 2:
            raise ValueError(f'Invalid joint_limits: {joint}')
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in limits) or limits[0] >= limits[1]:
            raise ValueError(f'Invalid joint_limits: {joint}')
    home = hardware.get('home_positions')
    if home is not None and (set(home) != set(names) or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in home.values())):
        raise ValueError('home_positions must specify all 12 finite joint positions')
    if home is not None:
        for joint, (low, high) in hardware.get('joint_limits', {}).items():
            if not low <= home[joint] <= high:
                raise ValueError(f'home_positions exceeds joint limits: {joint}')
    return hardware
