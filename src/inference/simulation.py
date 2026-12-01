"""Explicit simulation backend: never imports motor, camera or model libraries."""
from src.inference.async_predictor import AsyncChunkPredictor


class SimulatedRobot:
    def __init__(self, hardware):
        self.joint_names = hardware['joint_names']
        self.joint_limits = hardware.get('joint_limits', {})
        self.positions = dict.fromkeys(self.joint_names, 0.0)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def observe(self):
        return dict(self.positions)

    def send(self, action):
        self.positions.update(action)
        return dict(action)


class SimulatedPredictor(AsyncChunkPredictor):
    def __init__(self, robot, config):
        self.robot = robot
        self.actions_per_chunk = config['inference']['actions_per_chunk']
        super().__init__(self._infer, self._reset_simulation, config['inference']['chunk_size_threshold'],
                         config['inference']['aggregate_fn_name'],
                         new_action_weight=config['inference']['new_action_weight'])

    def _reset_simulation(self):
        self._sim_progress = 0.0

    def _infer(self, observation, task):
        self._sim_progress = min(1.0, self._sim_progress + 0.2)
        return [dict(observation) for _ in range(self.actions_per_chunk)], self._sim_progress
