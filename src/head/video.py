"""Export the exact sampled episodes with cached predictions and three camera views."""
from fractions import Fraction
import logging
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm.auto import tqdm

from src.common.io import project_path, read_json, write_json
from src.head.data import ProgressFrames, make_loader, close_loader
from src.head.evaluation import saved_sources
from src.head.visualization import short_task

LOG = logging.getLogger(__name__)
CAMERAS = ('observation.images.top', 'observation.images.left_wrist', 'observation.images.right_wrist')


def font(size):
    for path in ('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


class EpisodeVideo:
    """One original-FPS MP4; predictions are looked up by the original frame index."""
    def __init__(self, path, record, trace, step, cameras, encoder='auto'):
        self.path, self.record, self.cameras = Path(path), record, cameras
        self.trace = np.asarray(trace, dtype=np.float32)
        if self.trace.ndim != 2 or self.trace.shape[1] != 3:
            raise ValueError('Expected cached [frame, target, prediction] rows')
        self.trace = self.trace[np.argsort(self.trace[:, 0])]
        if self.trace.shape != (record['length'], 3) or not np.array_equal(self.trace[:, 0], np.arange(record['length'])):
            raise ValueError('Cached predictions do not cover every episode frame')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_name(self.path.stem + '.partial.mp4')
        self.rate = Fraction(str(record['fps']))
        self.time_base = 1 / self.rate
        self.count = 0
        self.width, self.height = 1440, 720
        self.font, self.small, self.large = font(23), font(17), font(29)
        self.background = Image.new('RGB', (self.width, self.height), '#f8fafc')
        draw = ImageDraw.Draw(self.background)
        draw.text((18, 9), f'{short_task(record["task"])} | S{record["source_index"]} / episode {record["episode_index"]}',
                  font=self.large, fill='#111827')
        draw.text((1110, 12), f'Checkpoint {step:,}', font=self.font, fill='#334155')
        draw.text((18, 47), record['repo_id'], font=self.small, fill='#475569')
        self.chart = Image.new('RGB', (980, 264), '#f8fafc')
        chart = ImageDraw.Draw(self.chart)
        chart.text((78, 4), 'Progress history  |  dashed: ground truth, blue: prediction', font=self.small, fill='#334155')
        for percent in (0, 25, 50, 75, 100):
            y = round(214 - percent * 1.8)
            chart.line((80, y, 950, y), fill='#dce3ea', width=1)
            chart.text((30, y - 10), str(percent), font=self.small, fill='#475569')
        chart.rectangle((80, 34, 950, 214), outline='#9ca3af', width=1)
        for start in range(0, 870, 18):
            stop = min(start + 10, 870)
            chart.line((80 + start, 214 - start * 180 / 870, 80 + stop, 214 - stop * 180 / 870),
                       fill='#252b34', width=2)
        chart.text((80, 231), '0 s', font=self.small, fill='#475569')
        duration = (record['length'] - 1) / record['fps']
        chart.text((825, 231), f'{duration:.2f} s', font=self.small, fill='#475569')
        self.previous = None
        self.container = self.stream = None
        last_error = None
        for candidate in (('h264_nvenc', 'libx264') if encoder == 'auto' else (encoder,)):
            try:
                self.container = av.open(str(self.temporary), 'w', format='mp4', options={'movflags': '+faststart'})
                self.stream = self.container.add_stream(candidate, rate=self.rate)
                self.stream.width, self.stream.height = self.width, self.height
                self.stream.pix_fmt, self.stream.time_base = 'yuv420p', self.time_base
                if candidate == 'h264_nvenc':
                    self.stream.bit_rate = 0
                    self.stream.options = {'preset': 'p4', 'rc': 'vbr', 'cq': '22'}
                else:
                    self.stream.options = {'preset': 'veryfast', 'crf': '22'}
                    self.stream.codec_context.thread_count = 4
                self.stream.codec_context.open()
                self.encoder = candidate
                break
            except Exception as exc:
                last_error = exc
                if self.container is not None:
                    try:
                        self.container.close()
                    except Exception:
                        pass  # Failed hardware initialization must still allow CPU fallback.
                    self.container = None
                self.temporary.unlink(missing_ok=True)
        else:
            raise RuntimeError('No usable video encoder') from last_error

    def write(self, frame_index, images):
        if frame_index != self.count or frame_index >= len(self.trace):
            raise ValueError('Video frame order does not match the cached predictions')
        _, actual, predicted = self.trace[frame_index]
        actual, predicted = float(actual), float(predicted)
        canvas = self.background.copy()
        for column, camera in enumerate(self.cameras):
            image = images[camera]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError('Video requires original uint8 RGB camera frames')
            resized = cv2.resize(image, (480, 360), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(resized), (480 * column, 80))
        draw = ImageDraw.Draw(canvas)
        for column, camera in enumerate(self.cameras):
            x = column * 480
            draw.rectangle((x, 80, x + 480, 110), fill='#111827')
            draw.text((x + 12, 84), camera.rsplit('.', 1)[-1].replace('_', ' ').title(), font=self.small, fill='white')
        draw.text((1010, 47), f'Frame {frame_index + 1}/{len(self.trace)}  |  {frame_index / self.record["fps"]:.2f} s',
                  font=self.small, fill='#475569')
        point = (round(80 + frame_index / max(len(self.trace) - 1, 1) * 870), round(214 - predicted * 180))
        if self.previous is not None:
            ImageDraw.Draw(self.chart).line((*self.previous, *point), fill='#1677c8', width=2)
        self.previous = point
        canvas.paste(self.chart, (0, 456))
        draw = ImageDraw.Draw(canvas)
        draw.line((point[0], 490, point[0], 670), fill='#df7a52', width=1)
        draw.ellipse((point[0] - 4, point[1] + 452, point[0] + 4, point[1] + 460), fill='#1677c8')
        error = (predicted - actual) * 100
        draw.text((1010, 485), f'True: {actual * 100:6.2f}%', font=self.large, fill='#252b34')
        draw.text((1010, 535), f'Pred: {predicted * 100:6.2f}%', font=self.large, fill='#1677c8')
        draw.text((1010, 585), f'Error: {error:+6.2f} pp', font=self.large,
                  fill='#b42318' if abs(error) > 5 else '#475569')
        for y, value, color in ((640, actual, '#374151'), (670, predicted, '#1677c8')):
            draw.rectangle((1010, y, 1405, y + 14), fill='#e2e8f0')
            draw.rectangle((1010, y, 1010 + round(395 * min(max(value, 0), 1)), y + 14), fill=color)
        frame = av.VideoFrame.from_image(canvas)
        frame.pts, frame.time_base = frame_index, self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self):
        if self.container is None:
            return
        try:
            if self.count != len(self.trace):
                raise ValueError(f'Incomplete video: {self.count}/{len(self.trace)} frames')
            for packet in self.stream.encode():
                self.container.mux(packet)
            self.container.close()
            self.container = None
            self.temporary.replace(self.path)
        except Exception:
            self.abort()
            raise

    def abort(self):
        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
            finally:
                self.container = None
        self.temporary.unlink(missing_ok=True)


def resolve_visualization_directory(value=None, root='artifacts/results/head_visualization'):
    if value:
        return project_path(value)
    root = project_path(root)
    candidates = sorted((p for p in root.iterdir() if (p / 'results.json').is_file() and (p / 'predictions.npz').is_file()), reverse=True) if root.exists() else []
    if not candidates:
        raise FileNotFoundError('No cached visualization. Run main.py head-visualize first.')
    return candidates[0]


def export_saved_videos(directory, config):
    """Read cached trajectories and original images only; never load a model."""
    directory = project_path(directory)
    result = read_json(directory / 'results.json')
    sources = saved_sources(read_json(project_path(result['run_dir']) / 'metadata/sources.json'))
    selections = result['selections']
    records = {(int(ep['source_index']), int(ep['episode_index'])): ep for ep in selections}
    if len(records) != len(selections):
        raise ValueError('Video selections contain duplicate episodes')
    cameras = tuple(config.get('video_cameras', CAMERAS))
    if len(cameras) != 3:
        raise ValueError('Specify three camera keys for the video layout')
    selected = [sorted(ep for si, ep in records if si == source) for source in range(len(sources))]
    dataset = ProgressFrames(sources, selected, return_uint8=True)
    runtime = dict(device='cpu', eval_batch_size=config.get('video_batch_size', 32), num_workers=0)
    loader = make_loader(dataset, runtime)
    previous_threads, previous_cv_threads = torch.get_num_threads(), cv2.getNumThreads()
    torch.set_num_threads(config.get('cpu_threads', 4))
    cv2.setNumThreads(1)
    active, active_key, offset, videos = None, None, 0, []
    try:
        with np.load(directory / 'predictions.npz') as archive:
            with tqdm(loader, desc='Saving test episode videos', unit='batch', dynamic_ncols=True) as progress:
                for batch in progress:
                    episodes = batch['episode_index'].reshape(-1).tolist()
                    frames = batch['frame_index'].reshape(-1).tolist()
                    source_ids = dataset.source_ids[offset:offset + len(frames)]
                    for position, (si, episode, frame) in enumerate(zip(source_ids, episodes, frames)):
                        key = (int(si), int(episode))
                        if key != active_key:
                            if active is not None:
                                active.close()
                            record = records[key]
                            task = short_task(record['task']).lower().replace(' ', '_')
                            relative = f'videos/{task}/s{key[0]}_episode_{key[1]:04d}.mp4'
                            trace = archive[f'source_{key[0]}_episode_{key[1]}']
                            active = EpisodeVideo(directory / relative, record, trace, result['checkpoint']['step'], cameras,
                                                  config.get('video_encoder', 'auto'))
                            active_key = key
                            videos.append(dict(source_index=key[0], episode_index=key[1], task=record['task'],
                                               path=relative, frames=record['length'], fps=record['fps'], encoder=active.encoder))
                            LOG.info('Saving %s', relative)
                        images = {camera: batch[camera][position].permute(1, 2, 0).numpy() for camera in cameras}
                        active.write(int(frame), images)
                    offset += len(frames)
            if active is not None:
                active.close()
        result['videos'] = videos
        write_json(directory / 'results.json', result)
        LOG.info('Saved %d test episode videos to %s', len(videos), directory / 'videos')
        return dict(output_dir=str(directory / 'videos'), count=len(videos), videos=videos)
    except Exception:
        if active is not None:
            active.abort()
        raise
    finally:
        close_loader(loader)
        torch.set_num_threads(previous_threads)
        cv2.setNumThreads(previous_cv_threads)
