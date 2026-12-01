"""Standard LeRobot configuration for the combined action/progress model."""
from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass('smolvla_progress')
@dataclass
class SmolVLAProgressConfig(SmolVLAConfig):
    progress_input_dim: int = 960
    progress_hidden_dim: int = 512
    progress_num_heads: int = 8
    load_vlm_weights: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not self.use_cache or self.n_obs_steps != 1:
            raise ValueError('smolvla_progress requires use_cache=true and n_obs_steps=1')
        if self.rtc_config is not None and self.rtc_config.enabled:
            raise ValueError('smolvla_progress currently supports synchronous inference, not RTC')
        if self.progress_input_dim <= 0 or self.progress_hidden_dim <= 0 or self.progress_num_heads <= 0:
            raise ValueError('Progress head dimensions must be positive')
        if self.progress_input_dim % self.progress_num_heads:
            raise ValueError('progress_input_dim must be divisible by progress_num_heads')
