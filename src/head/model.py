"""Progress from final SmolVLA VLM tokens, including contextualized state tokens."""
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from src.common.io import read_json, write_json


class AttentionProgressHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, num_heads=8):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden_dim=hidden_dim, num_heads=num_heads)
        self.query = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
        self.pool = nn.MultiheadAttention(input_dim, num_heads, batch_first=True)
        self.regressor = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
                                       nn.GELU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, tokens, valid_mask):
        valid_mask = valid_mask.bool()
        if tokens.ndim != 3 or valid_mask.shape != tokens.shape[:2]:
            raise ValueError('Expected tokens [batch, tokens, dim] and mask [batch, tokens]')
        if not valid_mask.any(dim=1).all():
            raise ValueError('Every observation must have at least one valid token')
        tokens = tokens.float()
        # All valid final-layer image, language AND state tokens are keys/values.
        pooled, _ = self.pool(self.query.expand(tokens.shape[0], -1, -1), tokens, tokens,
                              key_padding_mask=~valid_mask, need_weights=False)
        return self.regressor(pooled[:, 0]).squeeze(-1)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'config.json', self.config)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
                  str(directory / 'model.safetensors'))

    @classmethod
    def from_pretrained(cls, directory, device='cpu'):
        directory = Path(directory)
        model = cls(**read_json(directory / 'config.json'))
        model.load_state_dict(load_file(str(directory / 'model.safetensors')))
        return model.to(device).eval()


@torch.no_grad()
def final_vlm_tokens(policy, batch):
    """Run all VLM layers retained by the trained policy, followed by its final norm.

    State is projected by the *trained* state_proj, then processed by the VLM just
    like in SmolVLA inference. Return sequence outputs, never input embeddings.
    The standalone backbone contains no action expert. The legacy full-policy
    path also works without executing its expert. Preserve the prefix attention mask.
    """
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    policy.eval()
    images, image_masks = policy.prepare_images(batch)
    prefix, valid, attention = policy.model.embed_prefix(
        images, image_masks, batch['observation.language.tokens'],
        batch['observation.language.attention_mask'], state=policy.prepare_state(batch))
    outputs, _ = policy.model.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(valid, attention),
        position_ids=valid.long().cumsum(1) - 1, inputs_embeds=[prefix, None],
        past_key_values=None, use_cache=True)
    return outputs[0].detach(), valid.bool()


@torch.no_grad()
def predict_attention_progress(policy, head, preprocessed_batch):
    head.eval()
    return head(*final_vlm_tokens(policy, preprocessed_batch))
