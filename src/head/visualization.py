"""Plot complete held-out episode trajectories against their true progress labels."""
from collections import defaultdict
import logging
import random

import numpy as np
import torch
from tqdm.auto import tqdm

from src.common.io import project_path, read_json, write_json, timestamp_now
from src.common.checkpoints import resolve_run
from src.head.data import ProgressFrames, make_loader, close_loader
from src.head.evaluation import saved_sources
from src.head.inference import AttentionProgressPredictor

LOG = logging.getLogger(__name__)


def select_episodes(sources, test_split, count, seed):
    """Sample independently by task, using only the run's recorded test episodes."""
    if type(count) is not int or count < 1:
        raise ValueError('samples_per_task must be a positive integer')
    if len(sources) != len(test_split):
        raise ValueError('Saved sources and test split do not match')
    candidates = defaultdict(list)
    for si, (source, selected) in enumerate(zip(sources, test_split)):
        held_out = set(selected)
        for episode in source['episodes']:
            ep = int(episode['episode_index'])
            if ep not in held_out:
                continue
            for task in sorted(set(episode['tasks'])):
                candidates[str(task)].append(dict(source_index=si, episode_index=ep, task=str(task),
                    repo_id=source['repo_id'], revision=source['revision'], length=int(episode['length']),
                    fps=float(source['info']['fps'])))
    rng, result = random.Random(seed), []
    for task, episodes in sorted(candidates.items()):
        episodes.sort(key=lambda ep: (ep['repo_id'], ep['episode_index']))
        if len(episodes) < count:
            raise ValueError(f'{task}: only {len(episodes)} test episodes; requested {count}')
        for record in rng.sample(episodes, count):
            result.append(dict(record))
    if not result:
        raise ValueError('The saved test split has no episodes')
    return result


def short_task(task):
    text = task.lower()
    if 'lift the muddler' in text:
        return 'Muddler retrieve'
    if 'pick up the muddler' in text:
        return 'Muddler insert'
    if 'coffee powder' in text:
        return 'Coffee powder'
    if 'green tea' in text:
        return 'Matcha powder'
    if 'water' in text:
        return 'Water pour'
    return task


def plot_trajectories(output, selections, traces, step):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    tasks = sorted({ep['task'] for ep in selections})
    count = max(sum(ep['task'] == task for ep in selections) for task in tasks)
    overview, axes = plt.subplots(len(tasks), count, figsize=(4.2 * count, 2.8 * len(tasks)), squeeze=False)
    summary, artifacts = {}, []

    def draw(axis, record):
        key = (record['source_index'], record['episode_index'])
        trace = np.asarray(sorted(traces[key]), dtype=np.float64)
        frame, actual, predicted = trace.T
        errors = predicted - actual
        mae = float(np.abs(errors).mean() * 100)
        rmse = float(np.sqrt(np.square(errors).mean()) * 100)
        seconds = frame / record['fps']
        axis.plot(seconds, actual * 100, '--', color='#20252b', linewidth=1.5, label='Ground truth')
        axis.plot(seconds, predicted * 100, color='#1677c8', linewidth=1.05, alpha=0.95, label='Prediction')
        axis.fill_between(seconds, actual * 100, predicted * 100, color='#1677c8', alpha=0.10)
        axis.set_ylim(-4, 104)
        axis.set_xlim(0, max(float(seconds[-1]), 1 / record['fps']))
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.grid(alpha=0.22)
        axis.set_title(f"S{record['source_index']} / ep {record['episode_index']} | MAE {mae:.2f} pp", fontsize=10)
        return dict(**record, frames=len(frame), mae_percentage_points=mae, rmse_percentage_points=rmse)

    for row, task in enumerate(tasks):
        episodes = [ep for ep in selections if ep['task'] == task]
        detail, detail_axes = plt.subplots(len(episodes), 1, figsize=(11, 2.55 * len(episodes)), squeeze=False)
        records, all_errors = [], []
        for column, record in enumerate(episodes):
            measured = draw(axes[row, column], record)
            draw(detail_axes[column, 0], record)
            detail_axes[column, 0].set_ylabel('Progress (%)')
            detail_axes[column, 0].set_xlabel('Episode elapsed time (s)')
            detail_axes[column, 0].text(0.99, 0.04, record['repo_id'].split('/')[-1],
                transform=detail_axes[column, 0].transAxes, ha='right', fontsize=8, color='#555555')
            records.append(measured)
            trace = np.asarray(traces[(record['source_index'], record['episode_index'])])
            all_errors.extend((trace[:, 2] - trace[:, 1]).tolist())
        for column in range(len(episodes), count):
            axes[row, column].set_visible(False)
        axes[row, 0].set_ylabel(f'{short_task(task)}\nProgress (%)', fontsize=10)
        errors = np.asarray(all_errors)
        metrics = dict(episodes=len(episodes), frames=len(errors),
                       mae_percentage_points=float(np.abs(errors).mean() * 100),
                       rmse_percentage_points=float(np.sqrt(np.square(errors).mean()) * 100),
                       samples=records)
        summary[task] = metrics
        detail.suptitle(f'{short_task(task)} | test episodes | checkpoint step {step:,}\n'
                        f'MAE {metrics["mae_percentage_points"]:.2f} pp | RMSE {metrics["rmse_percentage_points"]:.2f} pp', fontsize=14)
        detail_axes[0, 0].legend(loc='upper left')
        detail.tight_layout(rect=(0, 0, 1, 0.95))
        name = f'{short_task(task).lower().replace(" ", "_")}.png'
        detail.savefig(output / name, dpi=160, facecolor='white')
        plt.close(detail)
        artifacts.append(name)
    for axis in axes[-1]:
        axis.set_xlabel('Episode elapsed time (s)')
    axes[0, 0].legend(loc='upper left', fontsize=8)
    overview.suptitle(f'Test-set progress: ground truth vs prediction | checkpoint step {step:,}\n'
                      f'{count} randomly sampled episodes per task; every frame; progress error in percentage points (pp)', fontsize=15)
    overview.tight_layout(rect=(0, 0, 1, 0.95))
    overview.savefig(output / 'overview.png', dpi=160, facecolor='white')
    plt.close(overview)
    return summary, ['overview.png', *artifacts]


def run_visualization(config):
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.get('cpu_threads', 4))
        return _run_visualization(config)
    finally:
        torch.set_num_threads(previous_threads)


def _run_visualization(config):
    directory = resolve_run(config['run_dir'], config['runs_root'], config['checkpoint'])
    reference = read_json(directory / f'{config["checkpoint"]}.json')
    sources = saved_sources(read_json(directory / 'metadata/sources.json'))
    test_split = read_json(directory / 'metadata/split.json')['test']
    selections = select_episodes(sources, test_split, config['samples_per_task'], config['seed'])
    selected_ids = [sorted({ep['episode_index'] for ep in selections if ep['source_index'] == si}) for si in range(len(sources))]
    dataset = ProgressFrames(sources, selected_ids, return_uint8=True)
    predictor = AttentionProgressPredictor.from_pretrained(directory, config['device'], config['checkpoint'])
    runtime = dict(predictor.runtime, **config, eval_batch_size=config['batch_size'])
    loader = make_loader(dataset, runtime)
    traces, offset = defaultdict(list), 0
    LOG.info('Visualizing %d episodes (%d frames), run=%s, checkpoint=%s', len(selections), len(dataset), directory.name, reference['checkpoint'])
    try:
        with tqdm(loader, desc='Episode progress predictions', unit='batch', dynamic_ncols=True) as progress:
            for batch in progress:
                targets = batch.pop('progress_target').numpy()
                frames = batch['frame_index'].reshape(-1).numpy()
                episodes = batch['episode_index'].reshape(-1).numpy()
                predicted = predictor.predict(batch).float().cpu().numpy()
                source_ids = dataset.source_ids[offset:offset + len(predicted)]
                for si, episode, frame, target, value in zip(source_ids, episodes, frames, targets, predicted):
                    key = (int(si), int(episode))
                    traces[key].append((int(frame), float(target), float(value)))
                offset += len(predicted)
    finally:
        close_loader(loader)
    for record in selections:
        key = (record['source_index'], record['episode_index'])
        if sorted(frame for frame, _, _ in traces[key]) != list(range(record['length'])):
            raise RuntimeError(f'Incomplete episode prediction: {key}')
    output = project_path(config['output_dir']) / f'{directory.name}_step{reference["step"]:06d}_{timestamp_now()}'
    output.mkdir(parents=True)
    summary, artifacts = plot_trajectories(output, selections, traces, reference['step'])
    np.savez_compressed(output / 'predictions.npz', **{f'source_{si}_episode_{ep}': np.asarray(values, dtype=np.float32)
                                                   for (si, ep), values in traces.items()})
    result = dict(run_dir=str(directory), checkpoint=reference, split='test', seed=config['seed'],
                  samples_per_task=config['samples_per_task'], config=config, selections=selections,
                  per_task=summary, artifacts=artifacts, output_dir=str(output))
    write_json(output / 'results.json', result)
    if config.get('save_videos', False):
        from src.head.video import export_saved_videos
        exported = export_saved_videos(output, config)
        result['videos'] = exported['videos']
    LOG.info('Saved episode comparison plots: %s', output)
    return result
