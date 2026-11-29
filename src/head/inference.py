"""Frozen observation backbone and saved-head inference API."""
import torch
from contextlib import nullcontext
from src.common.io import project_path, read_json
from src.common.model_source import resolve_model
from src.common.checkpoints import checkpoint_path
from src.head.model import AttentionProgressHead, final_vlm_tokens
from src.head.preprocessing import prepare_image_batch

def load_policy(model_config, device):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # register policy type
    from src.head.backbone import ProgressBackbone
    from lerobot.policies.factory import make_pre_post_processors
    root, record = resolve_model(model_config)
    config = PreTrainedConfig.from_pretrained(root)
    if config.type != 'smolvla':
        raise ValueError('Progress training requires a SmolVLA policy')
    config.device, config.load_vlm_weights, config.compile_model = str(device), False, False
    # Exported weights remain authoritative; only replace the exporting PC's asset paths.
    config.vlm_model_name = model_config['vlm_model_name']
    policy = ProgressBackbone.from_pretrained(root, config=config, device=device)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=root,
        preprocessor_overrides={'device_processor': {'device': str(device)},
                                'tokenizer_processor': {'tokenizer_name': config.vlm_model_name}},
        postprocessor_overrides={'device_processor': {'device': str(device)}})
    processor_config = read_json(root / 'policy_preprocessor.json')
    rename = next((s['config'].get('rename_map', {}) for s in processor_config['steps']
                   if s['registry_name'] == 'rename_observations_processor'), {})
    record.update(local_path=str(root), vlm_model_name=config.vlm_model_name,
                  num_vlm_layers=policy.model.vlm_with_expert.num_vlm_layers,
                  backbone_only=True, loaded_tensors=len(policy.loaded_tensor_names),
                  backbone_parameters=sum(p.numel() for p in policy.parameters()),
                  rename_map=rename)
    return policy, preprocessor, record


def feature_context(config):
    if config['device'].startswith('cuda') and config['feature_precision'] != 'float32':
        return torch.autocast('cuda', dtype=getattr(torch, config['feature_precision']))
    return nullcontext()


class AttentionProgressPredictor:
    """Load a saved head with exactly the frozen policy used to train it."""
    @classmethod
    def from_pretrained(cls, run_directory, device='cuda', checkpoint='best'):
        directory = project_path(run_directory)
        config = read_json(directory / 'configs/train.json')
        source = read_json(directory / 'metadata/model_source.json')
        model_config = dict(config['model'])
        if project_path(source['local_path']).is_dir():
            model_config['source'] = str(project_path(source['local_path']))
        elif source.get('repo_id') and source.get('revision'):
            model_config.update(source=source['repo_id'], revision=source['revision'])
        elif 'revision' not in source:
            raise FileNotFoundError(f'Saved local backbone is missing: {source["local_path"]}; restore the model used to train this head')
        predictor = cls()
        predictor.policy, predictor.preprocessor, _ = load_policy(model_config, device)
        predictor.head = AttentionProgressHead.from_pretrained(checkpoint_path(directory, checkpoint) / 'head', device)
        predictor.runtime = dict(config['training'], device=str(device))
        return predictor

    @torch.no_grad()
    def predict(self, observation_batch):
        observation_batch = prepare_image_batch(observation_batch, self.runtime['device'])
        with feature_context(self.runtime):
            tokens, valid = final_vlm_tokens(self.policy, self.preprocessor(observation_batch))
        return self.head(tokens, valid)
