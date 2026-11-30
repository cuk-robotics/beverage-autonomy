"""Bounded, per-job averages for asynchronous inference telemetry."""


class InferenceStats:
    def __init__(self):
        self.samples = self.steady_samples = 0
        self.inference_seconds = self.executed_steps = 0.0
        self.overlap_steps = self.overlap_seconds = 0.0
        self.rotation_error_sum = self.gripper_error_sum = 0.0
        self.rotation_error_count = self.gripper_error_count = 0

    def add(self, sample):
        self.samples += 1
        self.inference_seconds += sample['inference_seconds']
        if not sample['initial']:
            self.steady_samples += 1
            self.executed_steps += sample['executed_steps']
            self.overlap_steps += sample['overlap_steps']
            self.overlap_seconds += sample['overlap_seconds']
        for group in ('rotation', 'gripper'):
            setattr(self, f'{group}_error_sum', getattr(self, f'{group}_error_sum') + sample[f'{group}_error_sum'])
            setattr(self, f'{group}_error_count', getattr(self, f'{group}_error_count') + sample[f'{group}_error_count'])
        return {
            'samples': self.samples, 'steady_samples': self.steady_samples,
            'mean_inference_ms': self.inference_seconds * 1000 / self.samples,
            'mean_executed_steps': self.executed_steps / self.steady_samples if self.steady_samples else None,
            'mean_overlap_steps': self.overlap_steps / self.steady_samples if self.steady_samples else None,
            'mean_overlap_seconds': self.overlap_seconds / self.steady_samples if self.steady_samples else None,
            'overlap_mae_degrees': self.rotation_error_sum / self.rotation_error_count if self.rotation_error_count else None,
            'gripper_mae': self.gripper_error_sum / self.gripper_error_count if self.gripper_error_count else None,
        }
