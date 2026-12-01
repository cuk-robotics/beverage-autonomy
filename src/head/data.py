"""Source revisions, episode splits and bounded video-loading queues."""
import csv
import gc
from collections import defaultdict
import logging
import random
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from src.common.io import project_path, read_json
from src.common.model_source import hub_reference

LOG = logging.getLogger(__name__)

def prepare_sources(config, metadata_only=False):
    from huggingface_hub import HfApi, snapshot_download
    urls = read_json(project_path(config['links_file']))['urls']
    repos = [hub_reference(url, 'dataset')[0] for url in urls]
    if not repos or len(set(repos)) != len(repos):
        raise ValueError('Dataset links must be nonempty and unique')
    storage = project_path(config['storage'])
    catalog_path = storage / 'catalog.json'
    catalog = read_json(catalog_path).get('sources', {}) if catalog_path.exists() else {}
    sources = []
    for repo in repos:
        requested = config.get('revision', 'main')
        source_root = storage / 'sources' / repo
        root = None
        if not metadata_only:
            # Normal training uses local data directly, without a remote revision
            # check, repository file listing, size comparison or frame scan.
            pinned = source_root / requested
            registered = catalog.get(repo, {})
            if (pinned / 'meta/info.json').exists():
                root = pinned
            elif requested == 'main':
                cached = source_root / str(registered.get('commit', ''))
                if registered.get('commit') and (cached / 'meta/info.json').exists():
                    root = cached
                elif source_root.exists():
                    candidates = [p for p in source_root.iterdir() if (p / 'meta/info.json').exists()]
                    if candidates:
                        root = max(candidates, key=lambda p: p.stat().st_mtime_ns)
        if root is None:
            revision = HfApi().dataset_info(repo, revision=requested).sha
            root = source_root / revision
            kwargs = {'allow_patterns': ['meta/**', 'episode_mapping.csv', 'README*']} if metadata_only else {}
            snapshot_download(repo, repo_type='dataset', revision=revision, local_dir=root, **kwargs)
        revision = root.name
        info = read_json(root / 'meta/info.json')
        episodes = pd.concat([pd.read_parquet(p) for p in sorted((root / 'meta/episodes').rglob('*.parquet'))],
                             ignore_index=True).sort_values('episode_index').to_dict('records')
        mapping = {}
        mapping_path = next((p for p in (root / 'meta/episode_mapping.csv', root / 'episode_mapping.csv') if p.exists()), None)
        if mapping_path:
            with mapping_path.open(encoding='utf-8-sig', newline='') as handle:
                mapping = {int(row['episode_index']): row for row in csv.DictReader(handle)}
        for ep in episodes:
            origin = mapping.get(int(ep['episode_index']), {})
            ep['identity'] = episode_identity(repo, int(ep['episode_index']), origin)
        sources.append(dict(repo_id=repo, revision=revision, root=str(root), info=info, episodes=episodes))
        LOG.info('%s: %d episodes, %d frames', repo, len(episodes), info['total_frames'])
    return sources


def episode_identity(repo, episode, origin):
    original_repo = origin.get('source_dataset_id') or origin.get('source_repo_id')
    original_ep = origin.get('source_episode_index')
    if original_repo and original_ep not in (None, ''):
        return original_repo, int(original_ep)
    if origin.get('source_session'):
        original_ep = origin.get('source_episode', original_ep)
        if original_ep not in (None, ''):
            return 'session:' + origin['source_session'], int(original_ep)
    # These legacy P1 exports split one demonstration into insert/retrieve phases.
    if 'so101_muddler_' in repo and original_ep not in (None, ''):
        family = re.sub(r'_muddler_(insert|retrieve)_', '_muddler_', repo)
        family = re.sub(r'_(raw|masked)$', '', family)
        return family + ':' + origin.get('beverage', ''), int(original_ep)
    return repo, episode


def split_episodes(sources, validation_fraction=0.1, test_fraction=0.1, split_seed=1000):
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError('Validation and test fractions must be positive and sum to less than one')
    # Shared provenance stays in one split, even across multiple source repositories.
    units = defaultdict(list)
    for si, source in enumerate(sources):
        for ep in source['episodes']:
            units[tuple(ep.get('identity', (source['repo_id'], int(ep['episode_index']))))].append((si, ep))
    strata = defaultdict(list)
    for identity, entries in sorted(units.items()):
        group = tuple(sorted({(sources[si]['repo_id'], tuple(sorted(ep['tasks']))) for si, ep in entries}))
        strata[group].append((identity, entries))
    rng, result = random.Random(split_seed), {k: [[] for _ in sources] for k in ('train', 'validation', 'test')}
    for group, entries in sorted(strata.items()):
        if len(entries) < 3:
            raise ValueError(f'Need at least 3 independent episodes per source/task stratum: {group}')
        rng.shuffle(entries)
        nv = max(1, round(len(entries) * validation_fraction))
        nt = max(1, round(len(entries) * test_fraction))
        if nv + nt >= len(entries):
            raise ValueError('Split fractions leave no training episodes in a stratum')
        for split, selected in [('validation', entries[:nv]), ('test', entries[nv:nv + nt]),
                                ('train', entries[nv + nt:])]:
            for _, unit_entries in selected:
                for si, ep in unit_entries:
                    result[split][si].append(int(ep['episode_index']))
    return {k: [sorted(ids) for ids in values] for k, values in result.items()}


def validate_features(sources, policy, model_record):
    expected = policy.config.input_features
    names = None
    for source in sources:
        features = source['info']['features']
        renamed = {model_record['rename_map'].get(k, k): v for k, v in features.items()}
        for key, feature in expected.items():
            actual = tuple(renamed.get(key, {}).get('shape', ()))
            # LeRobot metadata stores RGB as HWC; the reader produces CHW tensors.
            if key.startswith('observation.images.') and len(actual) == 3 and actual[-1] == 3:
                actual = (actual[-1], *actual[:2])
            if actual != tuple(feature.shape):
                raise ValueError(f"{source['repo_id']}: incompatible model input {key}")
        current = features['observation.state'].get('names')
        if names is not None and current != names:
            raise ValueError('State joint names/order differ between datasets')
        names = current


class ProgressFrames(Dataset):
    """Keep sampled frame order; batch decode only the frames already requested."""
    def __init__(self, sources, episode_ids, transform=None, return_uint8=False):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from src.data.batch_video import enable_batch_video
        self.datasets, self.lengths, indices, source_ids = [], [], [], []
        for si, (source, selected) in enumerate(zip(sources, episode_ids)):
            data = LeRobotDataset(source['repo_id'], root=source['root'], revision=source['revision'],
                                  video_backend='pyav', image_transforms=transform, return_uint8=return_uint8)
            self.datasets.append(enable_batch_video(data))
            self.lengths.append({int(ep['episode_index']): int(ep['length']) for ep in source['episodes']})
            selected = set(selected)
            for ep in source['episodes']:
                if int(ep['episode_index']) in selected:
                    frames = np.arange(int(ep['dataset_from_index']), int(ep['dataset_to_index']), dtype=np.int64)
                    indices.append(frames)
                    source_ids.append(np.full(len(frames), si, dtype=np.int16))
        self.indices, self.source_ids = np.concatenate(indices), np.concatenate(source_ids)

    def __len__(self):
        return len(self.indices)

    def annotate(self, sample, source):
        sample = dict(sample)
        length = self.lengths[source][int(sample['episode_index'])]
        sample['progress_target'] = torch.tensor(float(sample['frame_index']) / max(length - 1, 1), dtype=torch.float32)
        return sample

    def __getitem__(self, index):
        si = int(self.source_ids[index])
        return self.annotate(self.datasets[si][int(self.indices[index])], si)

    def __getitems__(self, indices):
        groups, output = defaultdict(list), [None] * len(indices)
        for position, index in enumerate(indices):
            groups[int(self.source_ids[index])].append((position, int(self.indices[index])))
        for si, entries in groups.items():
            data, ids = self.datasets[si], [i for _, i in entries]
            samples = data.__getitems__(ids) if hasattr(data, '__getitems__') else [data[i] for i in ids]
            for (position, _), sample in zip(entries, samples):
                output[position] = self.annotate(sample, si)
        return output


class PhaseRandomSampler(Sampler):
    """Preserve an epoch's shuffled order across validation phases."""
    def __init__(self, size, seed):
        self.size, self.samples_per_phase = size, size
        self.generator = torch.Generator().manual_seed(seed)
        self.order, self.position = [], 0

    def __len__(self):
        return self.samples_per_phase

    def __iter__(self):
        for _ in range(self.samples_per_phase):
            if self.position >= len(self.order):
                self.order = torch.randperm(self.size, generator=self.generator).tolist()
                self.position = 0
            index = self.order[self.position]
            self.position += 1
            yield index


def make_loader(dataset, config, train=False):
    workers = config['num_workers']
    kwargs = dict(batch_size=config['batch_size'] if train else config['eval_batch_size'],
                  num_workers=workers, pin_memory=config['device'].startswith('cuda'))
    if train:
        kwargs['sampler'] = PhaseRandomSampler(len(dataset), config['seed'])
    if workers:
        kwargs.update(prefetch_factor=config['prefetch_factor'],
                      persistent_workers=config.get('persistent_workers', True))
    return DataLoader(dataset, **kwargs)


def training_batches(loader, count):
    """Bound prefetch to this phase, keeping persistent workers idle during evaluation."""
    iterator = None
    try:
        if isinstance(loader.sampler, PhaseRandomSampler):
            # Bound prefetch to exactly this phase; no shuffled samples are discarded.
            loader.sampler.samples_per_phase = count * loader.batch_size
        for _ in range(count):
            if iterator is None:
                iterator = iter(loader)
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            yield batch
    finally:
        del iterator
        if not loader.persistent_workers:
            gc.collect()


def close_loader(loader):
    """Release persistent workers before the final test or after interruption."""
    iterator = getattr(loader, '_iterator', None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None
