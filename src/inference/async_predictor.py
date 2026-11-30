"""Nonblocking inference with timestep-aligned, overlapping action queues."""
from concurrent.futures import ThreadPoolExecutor
import time

AGGREGATE_WEIGHTS = {
    'weighted_average': (0.3, 0.7),
    'latest_only': (0.0, 1.0),
    'average': (0.5, 0.5),
    'conservative': (0.7, 0.3),
}


class AsyncChunkPredictor:
    def __init__(self, infer_chunk, reset_model, chunk_size_threshold=0.5,
                 aggregate_fn_name='weighted_average', clock=time.monotonic,
                 *, new_action_weight=0.7):
        self._infer_chunk, self._reset_model = infer_chunk, reset_model
        self.chunk_size_threshold = chunk_size_threshold
        self._weights = ((1.0 - new_action_weight, new_action_weight)
                         if aggregate_fn_name == 'weighted_average'
                         else AGGREGATE_WEIGHTS[aggregate_fn_name])
        self._clock = clock
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='policy-inference')
        self._generation = 0
        self._worker_generation = None
        self._future = None
        self._closed = False
        self.reset()

    def reset(self):
        # Only the worker touches the model. Detach stale task results here.
        self._generation += 1
        if self._future is not None:
            self._future.cancel()
        self._future = None
        self._actions = {}
        self._next_step = 0
        self._chunk_size = 0
        self._chunk_end = 0
        self._finish_chunks = False
        self._sent_steps = 0
        self._metrics = []
        self.chunk_generated = False
        self.progress = None
        self.progress_predicted_at = None

    def finish_chunk_before_recheck(self):
        # After the first completion candidate, preserve that chunk's remaining
        # horizon before consuming another progress result (including low ones).
        self._finish_chunks = True

    def action_sent(self):
        """Count policy commands successfully sent, excluding pose holds."""
        self._sent_steps += 1

    def drain_metrics(self):
        samples, self._metrics = self._metrics, []
        return samples

    def _generate(self, observation, task, generation):
        if self._worker_generation != generation:
            self._reset_model()
            self._worker_generation = generation
        started, sent = self._clock(), self._sent_steps
        actions, progress = self._infer_chunk(observation, task)
        finished = self._clock()
        return actions, progress, finished, finished - started, max(0, self._sent_steps - sent)

    def _submit(self, observation, task):
        snapshot = {key: value.copy() if hasattr(value, 'copy') else value
                    for key, value in observation.items()}
        # Observation is captured before this tick's action is sent.
        self._future_start = self._next_step
        self._future = self._executor.submit(self._generate, snapshot, task, self._generation)

    def _accept(self):
        actions, progress, predicted_at, duration, executed_steps = self._future.result()
        start = self._future_start
        self._future = None
        if not actions:
            raise ValueError('Model returned an empty action chunk')
        sample = dict(inference_seconds=duration, executed_steps=executed_steps,
                      initial=self._chunk_size == 0, overlap_steps=0,
                      rotation_error_sum=0.0, rotation_error_count=0,
                      gripper_error_sum=0.0, gripper_error_count=0)
        end = start + len(actions)
        if end <= self._next_step:
            self._metrics.append(sample)
            return  # Entire result has already elapsed; ignore its progress too.
        merged = {}
        old_weight, new_weight = self._weights
        for step in range(max(start, self._next_step), end):
            new = actions[step - start]
            old = self._actions.get(step)
            if old is not None:
                if old.keys() != new.keys():
                    raise ValueError('Overlapping chunks have different joints')
                sample['overlap_steps'] += 1
                for key in new:
                    group = 'gripper' if key.endswith('_gripper.pos') else 'rotation'
                    sample[f'{group}_error_sum'] += abs(old[key] - new[key])
                    sample[f'{group}_error_count'] += 1
                new = {key: old_weight * old[key] + new_weight * new[key] for key in new}
            merged[step] = new
        self._actions = merged
        self._chunk_size = len(actions)
        self._chunk_end = end
        self.progress, self.progress_predicted_at = progress, predicted_at
        self.chunk_generated = True
        self._metrics.append(sample)

    def predict(self, observation, task):
        if self._closed:
            raise RuntimeError('Inference worker is closed')
        self.chunk_generated = False
        if self._future is not None and self._future.done():
            error = self._future.exception()
            if error is not None:
                raise error
            if not self._finish_chunks or self._next_step >= self._chunk_end:
                self._accept()
        if self._future is None and (
                not self._actions or len(self._actions) <= self._chunk_size * self.chunk_size_threshold):
            self._submit(observation, task)
        action = self._actions.pop(self._next_step, None)
        if action is not None:
            self._next_step += 1
        return action, self.progress

    def close(self):
        if not self._closed:
            self._closed = True
            self.reset()
            self._executor.shutdown(wait=True, cancel_futures=True)
