"""Batch-local PyAV decoding without changing sampler order or image augmentation.

Uses the same seek, RGB conversion and timestamp matching as LeRobot's PyAV reader.
Containers are batch-local; distant timestamps are sought separately.
"""

# Seek/RGB/timestamp matching adapted from LeRobot v0.6.1 video_utils.py.
# Copyright 2024 The HuggingFace Inc. team. Apache-2.0; see LICENSE.lerobot.

from concurrent.futures import ThreadPoolExecutor
import os

import av
import torch

from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import FrameTimestampError

_pool = None
_pool_pid = None


def _decode_pool():
    global _pool, _pool_pid
    if _pool is None or _pool_pid != os.getpid():
        _pool, _pool_pid = ThreadPoolExecutor(max_workers=3), os.getpid()
    return _pool


def timestamp_groups(timestamps, max_gap_s):
    """Partition requested timestamps; never decode long unrequested stretches."""
    groups = []
    for timestamp in sorted(set(timestamps)):
        if not groups or timestamp - groups[-1][-1] > max_gap_s:
            groups.append([])
        groups[-1].append(timestamp)
    return groups


def decode_requests(path, timestamps, tolerance_s, max_gap_s):
    """Return exact requested RGB frames, using one open container per video path."""
    result = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if torch.utils.data.get_worker_info() is not None:
            container.streams.video[0].codec_context.thread_count = 2
        for queries in timestamp_groups(timestamps, max_gap_s):
            container.seek(round(queries[0] / stream.time_base) - 1,
                           backward=True, any_frame=False, stream=stream)
            frames, loaded_times = [], []
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                timestamp = float(frame.pts * stream.time_base)
                frames.append(frame)
                loaded_times.append(timestamp)
                if timestamp >= queries[-1]:
                    break
            if not frames:
                raise FrameTimestampError(f'No frames decoded from {path}: {queries}')
            distances = torch.cdist(torch.tensor(queries)[:, None], torch.tensor(loaded_times)[:, None], p=1)
            nearest, indices = distances.min(1)
            if not (nearest < tolerance_s).all():
                raise FrameTimestampError(f'Batch video timestamp mismatch: {path}, distances={nearest.tolist()}')
            # RGB conversion/copy is needed only for requested frames, not the
            # preceding keyframes decoded while seeking to a random timestamp.
            converted = {}
            for timestamp, index in zip(queries, indices.tolist()):
                if index not in converted:
                    rgb = frames[index].to_ndarray(format='rgb24')
                    converted[index] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
                result[timestamp] = converted[index]
    return result


class BatchVideoReader(DatasetReader):
    def _query_videos(self, query_timestamps, ep_idx):
        cache = self._batch_video_frames
        if cache is None:
            return super()._query_videos(query_timestamps, ep_idx)
        episode = self._meta.episodes[ep_idx]
        result = {}
        for camera, timestamps in query_timestamps.items():
            path = str(self.root / self._meta.get_video_file_path(ep_idx, camera))
            offset = episode[f'videos/{camera}/from_timestamp']
            # Stack copies prevent transforms on repeated samples from aliasing cached frames.
            frames = torch.stack([cache[path][offset + timestamp] for timestamp in timestamps])
            if not self._return_uint8:
                frames = frames.float() / 255.
            result[camera] = frames.squeeze(0)
        return result


class BatchVideoDataset(LeRobotDataset):
    def __getitems__(self, indices):
        """PyTorch's batched fetch hook; returned samples keep their original order."""
        indices = [int(index) for index in indices]
        if not indices:
            return []
        reader = self._ensure_reader()
        raw = reader.hf_dataset[indices]
        requests = {}
        for position in range(len(indices)):
            ep_idx = int(raw['episode_index'][position])
            abs_idx = int(raw['index'][position])
            current_ts = float(raw['timestamp'][position])
            query_indices = None
            if reader.delta_indices is not None:
                query_indices, _ = reader._get_query_indices(abs_idx, ep_idx)
            queries = reader._get_query_timestamps(current_ts, query_indices)
            episode = reader._meta.episodes[ep_idx]
            for camera, timestamps in queries.items():
                path = str(reader.root / reader._meta.get_video_file_path(ep_idx, camera))
                offset = episode[f'videos/{camera}/from_timestamp']
                requests.setdefault(path, []).extend(offset + timestamp for timestamp in timestamps)

        def decode(entry):
            path, timestamps = entry
            return path, decode_requests(path, timestamps, reader._tolerance_s,
                                         self._batch_video_max_gap_frames / self.fps + reader._tolerance_s)

        try:
            reader._batch_video_frames = dict(_decode_pool().map(decode, requests.items()))
            # All state/action padding, task lookup and random transforms remain upstream.
            return [self[index] for index in indices]
        finally:
            reader._batch_video_frames = None


def enable_batch_video(dataset, max_gap_frames=2):
    """Clone the read-only dataset facade, retaining its official metadata and transforms."""
    if max_gap_frames < 0:
        raise ValueError('max_gap_frames must be nonnegative')
    reader = dataset._ensure_reader()
    if reader._video_backend != 'pyav' or reader._meta.depth_keys or not reader._meta.video_keys:
        return dataset
    if isinstance(dataset, BatchVideoDataset):
        return dataset
    optimized = BatchVideoDataset.__new__(BatchVideoDataset)
    optimized.__dict__ = dataset.__dict__.copy()
    optimized_reader = BatchVideoReader.__new__(BatchVideoReader)
    optimized_reader.__dict__ = reader.__dict__.copy()
    optimized_reader._batch_video_frames = None
    optimized.reader = optimized_reader
    optimized._batch_video_max_gap_frames = max_gap_frames
    return optimized
