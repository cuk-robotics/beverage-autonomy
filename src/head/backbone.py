"""Load only the trained SmolVLA observation backbone, without action modules."""
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoProcessor, SmolVLMForConditionalGeneration
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel


class PrefixVLM(SmolVLMWithExpertModel):
    def __init__(self, policy_config):
        # Deliberately bypass the official constructor, which creates an action expert.
        nn.Module.__init__(self)
        config = AutoConfig.from_pretrained(policy_config.vlm_model_name)
        layers = policy_config.num_vlm_layers
        if layers > 0:
            config.text_config.num_hidden_layers = min(layers, config.text_config.num_hidden_layers)
        # Allocate no random weights or unused layers. assign=True materializes only
        # checkpoint tensors explicitly selected by load_backbone_weights below.
        with init_empty_weights(include_buffers=False):
            self.vlm = SmolVLMForConditionalGeneration(config=config)
        self.vlm.lm_head = None  # Vocabulary logits are not used by prefix inference.
        self.processor = AutoProcessor.from_pretrained(policy_config.vlm_model_name)
        self.config = config
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.num_attention_heads = config.text_config.num_attention_heads
        self.num_key_value_heads = config.text_config.num_key_value_heads
        self.freeze_vision_encoder, self.train_expert_only = True, True

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None):
        if past_key_values is not None or inputs_embeds[1] is not None:
            raise ValueError('Progress backbone supports observation prefix inference only')
        hidden = inputs_embeds[0]
        text = self.get_vlm_model().text_model
        # Identical prefix-prefill attention/MLP/norm computation to the official
        # VLM-with-expert forward. No expert, action suffix, or KV cache is needed.
        for index, layer in enumerate(text.layers):
            attention, _ = self.forward_attn_layer(
                [text.layers], [hidden], index, position_ids, attention_mask,
                hidden.shape[0], self.config.text_config.head_dim, use_cache=False)
            attended = attention[0].to(layer.self_attn.o_proj.weight.dtype)
            previous = hidden
            hidden = layer.self_attn.o_proj(attended)
            hidden += previous  # Match official autocast/in-place residual precision.
            residual = hidden.clone()
            hidden = layer.mlp(layer.post_attention_layernorm(hidden))
            hidden += residual
        return [text.norm(hidden), None], None


class PrefixModel(nn.Module):
    embed_prefix = VLAFlowMatching.embed_prefix

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vlm_with_expert = PrefixVLM(config)
        with torch.device('meta'):
            self.state_proj = nn.Linear(config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size)
        tokenizer = self.vlm_with_expert.processor.tokenizer
        self.fake_image_token = tokenizer.fake_image_token_id
        self.global_image_token = tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor([self.fake_image_token, self.global_image_token])
        self.image_end_token = torch.tensor([self.fake_image_token])
        self.add_image_special_tokens = config.add_image_special_tokens
        self.prefix_length = config.prefix_length


class ProgressBackbone(nn.Module):
    prepare_images = SmolVLAPolicy.prepare_images
    _pi_aloha_decode_state = SmolVLAPolicy._pi_aloha_decode_state

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = PrefixModel(config)

    def prepare_state(self, batch):
        state = SmolVLAPolicy.prepare_state(self, batch)
        return state.to(dtype=self.model.state_proj.weight.dtype)

    @classmethod
    def from_pretrained(cls, directory, config, device):
        backbone = cls(config)
        loaded = load_backbone_weights(backbone, Path(directory) / 'model.safetensors')
        if any(buffer.is_meta for buffer in backbone.buffers()):
            raise ValueError('Uninitialized observation backbone buffer')
        backbone.requires_grad_(False)
        backbone.to(device).eval()
        backbone.loaded_tensor_names = loaded
        return backbone


def load_backbone_weights(backbone, checkpoint):
    """Read only required tensors from the memory-mapped checkpoint, strictly."""
    expected_state = backbone.state_dict()
    expected = set(expected_state)
    allowed = ('model.vlm_with_expert.vlm.model.', 'model.state_proj.')
    if any(not key.startswith(allowed) for key in expected):
        raise ValueError('Unexpected non-backbone module in progress predictor')
    with safe_open(str(checkpoint), framework='pt', device='cpu') as handle:
        missing = expected - set(handle.keys())
        if missing:
            raise ValueError(f'Missing trained backbone tensors: {sorted(missing)}')
        # Never call get_tensor for lm_expert, action projections or the LM head.
        # The official loader copies into initialized parameters (assign=False),
        # converting checkpoint BF16 tensors to each target parameter's dtype.
        # Preserve that conversion while avoiding allocation of random weights.
        tensors = {key: handle.get_tensor(key).to(dtype=expected_state[key].dtype) for key in sorted(expected)}
    backbone.load_state_dict(tensors, strict=True, assign=True)
    return sorted(expected)
