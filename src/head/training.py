"""Standalone attention progress head training; the action expert is never loaded."""
from collections import defaultdict
import logging
import math
import random
import json
import numpy as np
import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from src.common.io import project_path, write_json, timestamp_now, run_logging
from src.head.model import AttentionProgressHead, final_vlm_tokens
from src.head.inference import load_policy, feature_context
from src.head.preprocessing import prepare_image_batch
from src.head.data import prepare_sources, split_episodes, validate_features, ProgressFrames, make_loader, training_batches, close_loader
from src.common.checkpoints import save_head_checkpoint, prune_checkpoints, checkpoint_path

LOG = logging.getLogger(__name__)

def lr_factor(step, config):
    warmup, total = config['warmup_steps'], config['steps']
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    fraction = min(1., (step - warmup) / max(total - warmup, 1))
    minimum = config['min_lr'] / config['lr']
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * fraction)) / 2


def batch_prediction(policy, preprocessor, head, batch, config):
    target, tasks = batch.pop('progress_target').to(config['device']), batch['task']
    batch = prepare_image_batch(batch, config['device'])
    with feature_context(config):
        tokens, valid = final_vlm_tokens(policy, preprocessor(batch))
    # The head remains float32 and has its own autograd graph over detached features.
    return head(tokens, valid), target, tasks


def metric_record(values):
    count, squared, absolute = values
    if count <= 0:
        raise ValueError('Cannot evaluate an empty dataset')
    return dict(frames=int(count), mse=float(squared / count),
                mae_percentage_points=float(100 * absolute / count),
                rmse_percentage_points=100 * math.sqrt(squared / count))


@torch.no_grad()
def evaluate(policy, preprocessor, head, loader, config, description='Validation'):
    head.eval()
    totals, per_task = np.zeros(3), defaultdict(lambda: np.zeros(3))
    with tqdm(loader, desc=description, unit='batch', leave=False, dynamic_ncols=True) as progress:
        for batch in progress:
            predicted, target, tasks = batch_prediction(policy, preprocessor, head, batch, config)
            errors = (predicted - target).double().cpu().numpy()
            for error, task in zip(errors, tasks):
                values = np.array([1., error * error, abs(error)])
                totals += values
                per_task[task] += values
            progress.set_postfix(loss=f'{totals[1] / totals[0]:.6f}', refresh=False)
    return dict(**metric_record(totals), per_task={k: metric_record(v) for k, v in per_task.items()})


def run(config, check_only=False):
    tc, dc = config['training'], config['dataset']
    if tc['steps'] <= 0 or not 0 <= tc['warmup_steps'] < tc['steps']:
        raise ValueError('Require 0 <= warmup_steps < steps')
    if not 0 <= tc['min_lr'] <= tc['lr'] or tc['lr'] <= 0:
        raise ValueError('Invalid learning rate range')
    if min(tc[k] for k in ['batch_size', 'eval_batch_size', 'eval_steps', 'log_steps', 'save_steps']) <= 0:
        raise ValueError('Batch sizes and log/eval/save intervals must be positive')
    if tc['keep_last_checkpoints'] < 1 or tc['num_workers'] < 0 or tc['prefetch_factor'] < 1:
        raise ValueError('Invalid checkpoint retention or loader settings')
    random.seed(tc['seed'])
    np.random.seed(tc['seed'])
    torch.manual_seed(tc['seed'])
    sources = prepare_sources(dc, metadata_only=check_only)
    split = split_episodes(sources, dc['validation_fraction'], dc['test_fraction'], dc['split_seed'])
    policy, preprocessor, model_record = load_policy(config['model'], tc['device'])
    if check_only:
        validate_features(sources, policy, model_record)
        LOG.info('Compatibility check passed; no training run or checkpoints created')
        return None
    output = project_path(tc['output_dir']) / timestamp_now()
    output.mkdir(parents=True)
    with run_logging(output), logging_redirect_tqdm():
        try:
            return train_run(config, sources, split, policy, preprocessor, model_record, output)
        except Exception:
            write_json(output / 'run.json', dict(mode='head-train', status='failed', timezone='Asia/Seoul'))
            LOG.exception('Head training failed')
            raise


def train_run(config, sources, split, policy, preprocessor, model_record, output):
    tc, dc = config['training'], config['dataset']
    write_json(output / 'configs/train.json', config)
    write_json(output / 'metadata/model_source.json', model_record)
    write_json(output / 'metadata/sources.json', [{k: s[k] for k in ('repo_id', 'revision', 'root')} for s in sources])
    write_json(output / 'metadata/split.json', split)
    summary = {name: dict(episodes=sum(map(len, ids)), frames=sum(
        int(ep['length']) for source, selected in zip(sources, ids)
        for ep in source['episodes'] if int(ep['episode_index']) in selected)) for name, ids in split.items()}
    write_json(output / 'metadata/data_summary.json', summary)
    write_json(output / 'run.json', dict(mode='head-train', status='training', timezone='Asia/Seoul'))
    LOG.info('Frozen policy parameters=%d; splits=%s; output=%s', sum(p.numel() for p in policy.parameters()), summary, output)
    import draccus
    from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig
    transform = ImageTransforms(draccus.decode(ImageTransformsConfig, dc['image_transforms']))
    loaders = {name: make_loader(ProgressFrames(sources, ids,
                                transform if name == 'train' else None, name != 'train'),
                                tc, name == 'train') for name, ids in split.items()}
    head = AttentionProgressHead(policy.model.vlm_with_expert.config.text_config.hidden_size,
                                 **config['head']).to(tc['device'])
    optimizer = torch.optim.AdamW(head.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, tc))
    best, step, interval = None, 0, np.zeros(3)

    def save_last():
        return save_head_checkpoint(output, step, head, dict(step=step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                        python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))

    progress = tqdm(total=tc['steps'], desc='Head training', unit='step', dynamic_ncols=True)
    display = {}
    try:
        while step < tc['steps']:
            until_eval = min(tc['steps'] - step, tc['eval_steps'] - step % tc['eval_steps'])
            for batch in training_batches(loaders['train'], until_eval):
                head.train()
                predicted, target, _ = batch_prediction(policy, preprocessor, head, batch, tc)
                loss = torch.nn.functional.mse_loss(predicted, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite progress loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), tc['grad_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                step += 1
                display['loss'] = f'{loss.detach().item():.6f}'
                progress.set_postfix(display, refresh=False)
                progress.update(1)
                errors = (predicted.detach() - target).double()
                interval += [len(errors), errors.square().sum().item(), errors.abs().sum().item()]
                if step % tc['log_steps'] == 0:
                    record = dict(step=step, split='train', lr=optimizer.param_groups[0]['lr'], **metric_record(interval))
                    append_metrics(output, record)
                    LOG.info('step=%d train_loss=%.6f lr=%.3e', step, record['mse'], record['lr'])
                    interval[:] = 0
                if step % tc['save_steps'] == 0 or step == tc['steps']:
                    save_last()  # Save before validation so its failures cannot discard this update.
                    prune_checkpoints(output, tc['keep_last_checkpoints'])
            metrics = evaluate(policy, preprocessor, head, loaders['validation'], tc)
            record = dict(step=step, split='validation', **metrics)
            append_metrics(output, record)
            display['val_loss'] = f'{metrics["mse"]:.6f}'
            progress.set_postfix(display)
            LOG.info('step=%d val_loss=%.6f', step, metrics['mse'])
            if best is None or metrics['mse'] < best['mse']:
                checkpoint = save_last()
                best = dict(step=step, loss=metrics['mse'], metric='progress_validation_mse',
                            checkpoint=checkpoint.relative_to(output).as_posix(), **metrics)
                write_json(output / 'best.json', best)
            prune_checkpoints(output, tc['keep_last_checkpoints'])
    except KeyboardInterrupt:
        save_last()
        prune_checkpoints(output, tc['keep_last_checkpoints'])
        write_json(output / 'run.json', dict(mode='head-train', status='interrupted', step=step, timezone='Asia/Seoul'))
        LOG.info('Interrupted at step %d. Current head and best validation head saved in %s', step, output)
        return output
    finally:
        progress.close()
        for loader in loaders.values():
            close_loader(loader)
    # Test is never read during model selection; evaluate the validation-best head once.
    best_head = AttentionProgressHead.from_pretrained(checkpoint_path(output) / 'head', tc['device'])
    try:
        test = evaluate(policy, preprocessor, best_head, loaders['test'], tc, 'Test')
    finally:
        close_loader(loaders['test'])
    write_json(output / 'evaluations/final_test.json', dict(selected_step=best['step'], **test))
    write_json(output / 'run.json', dict(mode='head-train', status='completed', step=step, timezone='Asia/Seoul'))
    LOG.info('Best val_loss=%.6f (step %d); test_loss=%.6f; saved=%s',
             best['mse'], best['step'], test['mse'], output)
    return output


def append_metrics(output, record):
    with (output / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
