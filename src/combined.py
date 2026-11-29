"""Export and load a SmolVLA action policy with its trained progress head."""
import hashlib
import shutil
import uuid
from pathlib import Path, PurePosixPath

import torch

from src.common.checkpoints import checkpoint_path
from src.common.io import project_path, read_json, write_json


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_combined(smolvla, head_run, output):
    """Accept policy/head runs (best) or explicit checkpoint directories."""
    source = project_path(smolvla)
    head_run, output = project_path(head_run), project_path(output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    policy_best = None
    if (source / 'best.json').is_file():
        policy_best = read_json(source / 'best.json')
        source = checkpoint_path(source, 'best') / 'pretrained_model'
    elif (source / 'pretrained_model').is_dir():
        source = source / 'pretrained_model'
    if (head_run / 'best.json').is_file():
        head_checkpoint = checkpoint_path(head_run, 'best')
        head_reference = read_json(head_run / 'best.json')
    else:
        head_checkpoint = head_run.parent if head_run.name == 'head' else head_run
        head_run = head_checkpoint.parent.parent
        if head_checkpoint.parent.name != 'checkpoints' or not head_checkpoint.name.isdigit():
            raise ValueError('Specify a head run or its numeric checkpoint/head directory')
        head_reference = dict(step=int(head_checkpoint.name),
                              checkpoint=head_checkpoint.relative_to(head_run).as_posix())
        best = read_json(head_run / 'best.json')
        if best['step'] == head_reference['step']:
            head_reference = best
    head_source = head_checkpoint / 'head'
    config = read_json(source / 'config.json')
    if config.get('type') != 'smolvla':
        raise ValueError('The action model must be a SmolVLA export')
    training = read_json(head_run / 'configs/train.json')
    record = read_json(head_run / 'metadata/model_source.json')
    trained_source = Path(record['local_path'])
    if not trained_source.is_dir():
        from src.common.model_source import resolve_model
        model_config = dict(training['model'])
        if record.get('repo_id'):
            model_config.update(source=record['repo_id'], revision=record['revision'])
        trained_source, _ = resolve_model(model_config)

    # A head is meaningful only with the observation features it was trained on.
    # Check exact policy/processor files, including normalization tensor contents.
    required = ['config.json', 'model.safetensors', 'policy_preprocessor.json',
                'policy_postprocessor.json']
    processors = set(required)
    for name in ('policy_preprocessor.json', 'policy_postprocessor.json'):
        for step in read_json(source / name)['steps']:
            state = step.get('state_file')
            if state:
                if Path(state).name != state:
                    raise ValueError(f'Processor state must be a file name: {state}')
                processors.add(state)
    for name in sorted(processors):
        selected, trained = source / name, trained_source / name
        if not selected.is_file() or not trained.is_file():
            raise FileNotFoundError(f'Missing model file required by this head: {name}')
        if file_digest(selected) != file_digest(trained):
            raise ValueError(f'Head was trained with a different SmolVLA export ({name})')

    from safetensors import safe_open
    head_config = read_json(head_source / 'config.json')
    with safe_open(str(source / 'model.safetensors'), framework='pt') as weights:
        hidden = weights.get_slice('model.state_proj.weight').get_shape()[0]
    if head_config['input_dim'] != hidden:
        raise ValueError('Head input dimension does not match the policy hidden dimension')
    if not (head_source / 'model.safetensors').is_file():
        raise FileNotFoundError(f'Missing head weights: {head_source}')

    if output.is_relative_to(source) or output.is_relative_to(head_run):
        raise ValueError('Export output must be outside the source checkpoint/run')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete package; do not overwrite existing exports.
    staging = output.parent / ('.combine-' + uuid.uuid4().hex)
    staging.mkdir()
    try:
        package = staging / 'package'
        policy_dir = package
        policy_dir.mkdir(parents=True)
        for name in sorted(processors - {'model.safetensors'}):
            shutil.copy2(source / name, policy_dir / name)
        if (source / 'train_config.json').is_file():
            shutil.copy2(source / 'train_config.json', policy_dir / 'train_config.json')
        standard_config = dict(config, type='smolvla_progress',
                               progress_input_dim=head_config['input_dim'],
                               progress_hidden_dim=head_config.get('hidden_dim', 512),
                               progress_num_heads=head_config.get('num_heads', 8),
                               load_vlm_weights=False, compile_model=False,
                               pretrained_path=None, use_amp=False,
                               vlm_model_name=training['model']['vlm_model_name'])
        write_json(package / 'config.json', standard_config)
        # Both branches are one state dict. The VLM occurs only under policy.*;
        # the progress branch stores only its attention pooling/regression head.
        from safetensors.torch import save_file
        tensors = {}
        for prefix, weights_path in [('policy', source / 'model.safetensors'),
                                     ('progress_head', head_source / 'model.safetensors')]:
            with safe_open(str(weights_path), framework='pt', device='cpu') as weights:
                tensors.update({f'{prefix}.{name}': weights.get_tensor(name) for name in weights.keys()})
        save_file(tensors, package / 'model.safetensors', metadata={'format': 'pt'})
        del tensors
        provenance = dict(policy_source=str(source), policy_best=policy_best,
                          head_run=str(head_run), head_checkpoint=head_reference,
                          head_model_source=record)
        test = head_run / 'evaluations/final_test.json'
        if test.is_file():
            test_record = read_json(test)
            if test_record.get('selected_step') == head_reference['step']:
                provenance['head_test'] = test_record
        write_json(package / 'provenance.json', provenance)
        manifest = dict(format='smolvla-progress', version=3, weights='model.safetensors',
                        policy='.', head='.',
                        inference='shared-prefix', prefix_precision='float32',
                        vlm_model_name=training['model']['vlm_model_name'],
                        feature_precision=training['training']['feature_precision'],
                        files={p.relative_to(package).as_posix(): file_digest(p)
                               for p in sorted(package.rglob('*')) if p.is_file()})
        write_json(package / 'combined.json', manifest)
        package.rename(output)
    finally:
        if staging.resolve().parent != output.parent.resolve():
            raise ValueError('Unexpected staging directory')
        shutil.rmtree(staging)
    return dict(output_dir=str(output), policy_checkpoint=str(source),
                head_checkpoint=str(head_checkpoint), head_step=head_reference['step'])


class CombinedPredictor(torch.nn.Module):
    """One observation prefix pass feeds both the action expert and progress head."""

    @classmethod
    def from_pretrained(cls, directory, device='cuda'):
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from src.head.model import AttentionProgressHead

        directory = project_path(directory)
        manifest = read_json(directory / 'combined.json')
        if manifest.get('format') != 'smolvla-progress' or manifest.get('version') not in (2, 3):
            raise ValueError('Expected a single-weight-file package; export again with combine-models')
        for name, digest in manifest['files'].items():
            relative = PurePosixPath(name.replace('\\', '/'))
            if relative.is_absolute() or '..' in relative.parts or ':' in name:
                raise ValueError(f'Invalid combined model filename: {name}')
            # Standard Hugging Face cache files may be symlinks to a blob store.
            path = directory.joinpath(*relative.parts)
            if not path.is_file() or file_digest(path) != digest:
                raise ValueError(f'Combined model file integrity check failed: {name}')
        if manifest['version'] == 3:
            from lerobot_policy_smolvla_progress.modeling_smolvla_progress import SmolVLAProgressPolicy
        root = directory / manifest['policy']
        config = PreTrainedConfig.from_pretrained(root)
        config.device, config.load_vlm_weights, config.compile_model = str(device), False, False
        config.vlm_model_name = manifest['vlm_model_name']
        if not config.use_cache or config.n_obs_steps != 1:
            raise ValueError('Shared-prefix inference requires use_cache=true and n_obs_steps=1')
        if config.rtc_config is not None and config.rtc_config.enabled:
            raise ValueError('Shared-prefix inference does not support RTC')
        predictor = cls()
        # Instantiate architecture only, then load BOTH branches from one file.
        # Do not call the policy's from_pretrained: there is no separate policy weights file.
        if manifest['version'] == 3:
            standard = SmolVLAProgressPolicy.from_pretrained(directory, config=config)
            predictor.policy, predictor.progress_head = standard.policy, standard.progress_head
        else:
            predictor.policy = SmolVLAPolicy(config)
            predictor.progress_head = AttentionProgressHead(**read_json(directory / manifest['head'] / 'config.json'))
            from safetensors.torch import load_model
            load_model(predictor, directory / manifest['weights'], strict=True, device='cpu')
        predictor.to(device).eval().requires_grad_(False)
        predictor.preprocessor, predictor.postprocessor = make_pre_post_processors(
            policy_cfg=config, pretrained_path=root,
            preprocessor_overrides={'device_processor': {'device': str(device)},
                                    'tokenizer_processor': {'tokenizer_name': config.vlm_model_name}},
            postprocessor_overrides={'device_processor': {'device': str(device)}})
        predictor.runtime = dict(device=str(device), feature_precision=manifest['feature_precision'])
        predictor.reset()
        return predictor

    @property
    def head(self):
        """Compatibility alias without registering duplicate head parameters."""
        return self.progress_head

    def forward(self, observation_batch, noise=None):
        """Return the next action and current progress through the shared VLM."""
        return self.predict(observation_batch, noise=noise)

    def reset(self):
        """Call at the start of each episode to clear the action queue."""
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def _forward(self, batch, noise=None, generate_actions=True):
        """Consume preprocessed observations; reuse the exact same prefix and KV cache.

        Float32 matches ordinary SmolVLA action inference. The head sees this
        shared prefix instead of performing its former separate BF16 VLM pass.
        """
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks, euler_integrate

        policy, model = self.policy, self.policy.model
        batch = policy._prepare_batch(dict(batch))
        state = policy.prepare_state(batch)
        if generate_actions and noise is None:
            noise = model.sample_noise(
                (state.shape[0], policy.config.chunk_size, policy.config.max_action_dim), state.device)
        images, image_masks = policy.prepare_images(batch)
        prefix, valid, attention = model.embed_prefix(
            images, image_masks, batch['observation.language.tokens'],
            batch['observation.language.attention_mask'], state=state)
        outputs, cache = model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(valid, attention),
            position_ids=valid.long().cumsum(1) - 1,
            past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
        progress = self.head(outputs[0], valid.bool())
        actions = None
        if generate_actions:
            actions = euler_integrate(
                lambda x, time: model.denoise_step(
                    prefix_pad_masks=valid, past_key_values=cache, x_t=x, timestep=time),
                noise, model.config.num_steps,
                rtc_processor=model.rtc_processor, rtc_enabled=False)
            actions = actions[:, :, :policy.config.action_feature.shape[0]]
            if policy.config.adapt_to_pi_aloha:
                actions = policy._pi_aloha_encode_actions(actions)
        return actions, progress

    def predict(self, observation_batch, noise=None):
        """Return next action in original units and progress in [0, 1].

        Input is a batched observation dict with camera images, state and task,
        using the same keys/units as head and SmolVLA training.
        """
        import torch
        from src.head.preprocessing import prepare_image_batch

        # Explicitly disable outer autocast: actions and head share one FP32
        # prefix, preserving the original action policy's inference precision.
        with torch.no_grad(), torch.autocast(device_type=self.runtime['device'].split(':')[0], enabled=False):
            batch = self.preprocessor(prepare_image_batch(dict(observation_batch), self.runtime['device']))
            queue = self.policy._queues['action']
            if queue and noise is not None:
                raise ValueError('Explicit noise is accepted only when the action queue is empty; call reset() first')
            actions, progress = self._forward(batch, noise=noise, generate_actions=not queue)
            if actions is not None:
                queue.extend(actions.transpose(0, 1)[:self.policy.config.n_action_steps])
            action = self.postprocessor(queue.popleft())
        return dict(action=action, progress=progress)
