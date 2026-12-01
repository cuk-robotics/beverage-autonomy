"""LeRobot policy interface; preprocessing and postprocessing stay external."""
import torch

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from src.combined import CombinedPredictor
from src.head.model import AttentionProgressHead

from .configuration_smolvla_progress import SmolVLAProgressConfig


class SmolVLAProgressPolicy(PreTrainedPolicy):
    config_class = SmolVLAProgressConfig
    name = 'smolvla_progress'
    # Reuse the tested single-prefix forward, with unchanged parameter names.
    _forward = CombinedPredictor._forward

    def __init__(self, config, **kwargs):
        super().__init__(config)
        config.load_vlm_weights = False  # The single checkpoint is authoritative.
        self.policy = SmolVLAPolicy(config)
        hidden = self.policy.model.vlm_with_expert.config.text_config.hidden_size
        if config.progress_input_dim != hidden:
            raise ValueError('Progress head dimension does not match SmolVLA')
        self.progress_head = AttentionProgressHead(
            config.progress_input_dim, config.progress_hidden_dim, config.progress_num_heads)
        self.reset()

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, strict=True, **kwargs):
        return super().from_pretrained(pretrained_name_or_path, strict=strict, **kwargs)

    @property
    def head(self):
        return self.progress_head

    def reset(self):
        self.policy.reset()
        self.last_progress = None

    def get_optim_params(self):
        return self.progress_head.parameters()

    @property
    def has_queued_actions(self):
        return bool(self.policy._queues['action'])

    @torch.no_grad()
    def select_action(self, batch, noise=None, *, update_progress=True, **kwargs):
        """Return normalized [batch, action_dim], as required by LeRobot.

        Pass preprocessed observations when refilling or measuring progress.
        A cached action can be consumed without a new batch or progress value.
        """
        self.eval()
        queue = self.policy._queues['action']
        if queue and noise is not None:
            raise ValueError('Call reset() before supplying noise to a nonempty action queue')
        if update_progress or not queue:
            with torch.autocast(device_type=next(self.parameters()).device.type, enabled=False):
                actions, progress = self._forward(batch, noise=noise, generate_actions=not queue)
            self.last_progress = progress.detach()
            if actions is not None:
                queue.extend(actions.transpose(0, 1)[:self.config.n_action_steps])
        return queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch, noise=None, **kwargs):
        """Standard synchronous chunk inference; does not consume the action queue."""
        self.eval()
        with torch.autocast(device_type=next(self.parameters()).device.type, enabled=False):
            actions, progress = self._forward(batch, noise=noise, generate_actions=True)
            self.last_progress = progress.detach()
            return actions

    def forward(self, batch, noise=None, **kwargs):
        """Combined inference on preprocessed observations, with normalized actions."""
        action = self.select_action(batch, noise=noise, **kwargs)
        return dict(action=action, progress=self.last_progress)
