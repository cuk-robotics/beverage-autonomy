"""Explicit simulation backend: never imports motor, camera or model libraries."""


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


class SimulatedPredictor:
    def __init__(self, robot):
        self.robot = robot
        self.reset()

    def reset(self):
        self.progress = 0.0

    def predict(self, observation, task):
        self.progress = min(1.0, self.progress + 0.2)
        return dict(observation), self.progress
