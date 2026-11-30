"""Installed LeRobot owns camera I/O, motor limits and policy preprocessing."""
from src.common.io import project_path, read_json
from src.inference.async_predictor import AsyncChunkPredictor
from src.common.model_source import resolve_policy_assets


class LeRobotArm:
    def __init__(self, hardware):
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
        from lerobot.robots.so_follower import SOFollowerConfig

        self.joint_names = hardware['joint_names']
        self.joint_limits = hardware.get('joint_limits', {})
        self.hardware = hardware
        cameras = {name: OpenCVCameraConfig(**settings) for name, settings in hardware['cameras'].items()}
        limits = hardware['max_relative_target']
        if not isinstance(limits, dict):
            limits = dict.fromkeys(('left', 'right'), limits)
        self.robot = BiSOFollower(BiSOFollowerConfig(
            id=hardware['id'], calibration_dir=project_path(hardware['calibration_dir']),
            left_arm_config=SOFollowerConfig(
                port=hardware['left_port'], use_degrees=True, max_relative_target=limits['left']),
            right_arm_config=SOFollowerConfig(
                port=hardware['right_port'], use_degrees=True, max_relative_target=limits['right']),
            cameras=cameras))
        if set(self.robot.action_features) != set(self.joint_names):
            raise ValueError('Configured joint names do not match the robot')

    def connect(self):
        # Use existing calibration only; never start an interactive calibration workflow.
        for arm in (self.robot.left_arm, self.robot.right_arm):
            if not arm.calibration:
                raise ValueError(f'Missing existing calibration for {arm.id}')
        self.robot.connect(calibrate=False)
        if not all(arm.is_calibrated for arm in (self.robot.left_arm, self.robot.right_arm)):
            raise ValueError('Motor calibration does not match the saved calibration; verify it before rollout')

    def disconnect(self):
        # A failed connection can leave one arm open.
        errors = []
        for arm in (self.robot.left_arm, self.robot.right_arm):
            try:
                if arm.is_connected:
                    arm.disconnect()
            except Exception as error:
                errors.append(str(error))
            for camera in arm.cameras.values():
                try:
                    if camera.is_connected:
                        camera.disconnect()
                except Exception as error:
                    errors.append(str(error))
            try:
                if arm.bus.is_connected:
                    arm.bus.disconnect()
            except Exception as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError('; '.join(errors))

    def observe(self):
        return self.robot.get_observation()

    def send(self, action):
        return self.robot.send_action(action)


class PolicyPredictor(AsyncChunkPredictor):
    def __init__(self, config, hardware):
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        # Explicit import also supports a source checkout without an editable install.
        import lerobot_policy_smolvla_progress  # noqa: F401

        self.torch, self.joint_names = torch, hardware['joint_names']
        self.device = config['device']
        path = resolve_policy_assets(config['model'])
        policy_config = PreTrainedConfig.from_pretrained(path)
        if policy_config.type != 'smolvla_progress':
            raise ValueError('Pipeline requires the combined smolvla_progress policy')
        policy_config.device = self.device
        self.policy = get_policy_class(policy_config.type).from_pretrained(path, config=policy_config)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_config, pretrained_path=path,
            preprocessor_overrides={'device_processor': {'device': self.device}},
            postprocessor_overrides={'device_processor': {'device': self.device}})
        self.image_keys = list(policy_config.image_features)
        if policy_config.input_features['observation.state'].shape != (len(self.joint_names),):
            raise ValueError('Robot state dimension does not match the model')
        if policy_config.output_features['action'].shape != (len(self.joint_names),):
            raise ValueError('Robot action dimension does not match the model')
        if {key.removeprefix('observation.images.') for key in self.image_keys} != set(hardware['cameras']):
            raise ValueError('Configured cameras do not match the model')

        self.actions_per_chunk = config['inference']['actions_per_chunk']
        if self.actions_per_chunk > policy_config.n_action_steps:
            raise ValueError('actions_per_chunk must not exceed model n_action_steps')
        super().__init__(self._infer, self._reset_policy, config['inference']['chunk_size_threshold'],
                         config['inference']['aggregate_fn_name'],
                         new_action_weight=config['inference']['new_action_weight'])

    def _reset_policy(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def _infer(self, observation, task):
        import math
        import numpy as np
        from lerobot.policies.utils import prepare_observation_for_inference

        frame = {'observation.state': np.array([observation[key] for key in self.joint_names], dtype=np.float32)}
        frame.update({key: observation[key.removeprefix('observation.images.')] for key in self.image_keys})
        with self.torch.inference_mode():
            batch = self.pre(prepare_observation_for_inference(
                frame, self.torch.device(self.device), task=task, robot_type='bi_so_follower'))
            normalized = self.policy.predict_action_chunk(batch)
            progress = self.policy.last_progress.item()
            actions = []
            for step in range(min(self.actions_per_chunk, normalized.shape[1])):
                values = self.post(normalized[:, step, :]).reshape(-1).cpu().tolist()
                if len(values) != len(self.joint_names) or not all(math.isfinite(v) for v in values):
                    raise ValueError('Model must return finite actions for all joints')
                actions.append(dict(zip(self.joint_names, values, strict=True)))
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError('Model progress must be finite and within [0, 1]')
        return actions, progress


def validate_assets(config, hardware):
    """Fetch/read config metadata only; never load weights or open a port."""
    path = resolve_policy_assets(config['model'], metadata_only=True)
    model = read_json(path / 'config.json')
    if model['type'] != 'smolvla_progress':
        raise ValueError('Expected a combined smolvla_progress checkpoint')
    if config['inference']['actions_per_chunk'] > model['n_action_steps']:
        raise ValueError('actions_per_chunk must not exceed model n_action_steps')
    if model['input_features']['observation.state']['shape'] != [len(hardware['joint_names'])]:
        raise ValueError('State dimensions do not match')
    if model['output_features']['action']['shape'] != [len(hardware['joint_names'])]:
        raise ValueError('Action dimensions do not match')
    cameras = {key.removeprefix('observation.images.') for key in model['input_features'] if key.startswith('observation.images.')}
    if cameras != set(hardware['cameras']):
        raise ValueError('Camera names do not match the trained model')
    for name, camera in hardware['cameras'].items():
        expected = model['input_features'][f'observation.images.{name}']['shape']
        if expected != [3, camera['height'], camera['width']]:
            raise ValueError(f'Camera resolution differs from the trained model: {name}')
    calibration = project_path(hardware['calibration_dir'])
    for arm in ('left', 'right'):
        if not (calibration / f'{hardware["id"]}_{arm}.json').is_file():
            raise ValueError(f'Missing calibration: {hardware["id"]}_{arm}.json in {calibration}')
