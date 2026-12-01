"""Device-independent task sequencing. All time is monotonic and injectable."""
import math
import time

INSERT = 'Pick up the muddler and lower it into the cup.'
RETRIEVE = 'Lift the muddler out of the cup and return it to its holder.'


class Stopped(Exception):
    pass


class Preempted(Exception):
    def __init__(self, task, seconds):
        self.task, self.seconds = task, seconds


class BeverageController:
    def __init__(self, config, robot, predictor, emit, poll=lambda: None,
                 clock=time.monotonic, sleep=time.sleep):
        self.config, self.robot, self.predictor = config, robot, predictor
        self.emit, self.poll, self.clock, self.sleep = emit, poll, clock, sleep
        self.period = 1 / config['fps']

    def checkpoint(self):
        command = self.poll()
        if command == 'stop':
            raise Stopped()
        if isinstance(command, tuple):
            raise Preempted(*command)

    def tick(self, started=None):
        self.checkpoint()
        elapsed = 0 if started is None else self.clock() - started
        self.sleep(max(0, self.period - elapsed))

    def positions(self, observation=None):
        observation = self.robot.observe() if observation is None else observation
        positions = {key: float(observation[key]) for key in self.robot.joint_names}
        if not all(math.isfinite(position) for position in positions.values()):
            raise ValueError('Robot returned a non-finite joint position')
        return positions

    def validate_target(self, action):
        if set(action) != set(self.robot.joint_names) or any(not math.isfinite(float(x)) for x in action.values()):
            raise ValueError('Action must contain finite targets for all configured joints')
        for joint, (low, high) in self.robot.joint_limits.items():
            if not low <= action[joint] <= high:
                raise ValueError(f'Target outside configured joint limits: {joint}')

    def send(self, action):
        self.validate_target(action)
        self.robot.send(action)

    def hold(self, seconds, *, target=None):
        if target is None:
            target = self.positions()
        deadline = self.clock() + seconds
        while self.clock() < deadline:
            self.checkpoint()
            self.send(target)
            self.sleep(min(self.period, max(0, deadline - self.clock())))

    def move(self, target, seconds, tolerance, timeout, interruptible=True, *, moving_joints=None):
        self.validate_target(target)
        moving_joints = target if moving_joints is None else moving_joints
        start = self.positions()
        begun = self.clock()
        while True:
            if interruptible:
                self.checkpoint()
            elapsed = self.clock() - begun
            fraction = min(elapsed / seconds, 1)
            command = dict(target)
            for key in moving_joints:
                command[key] = start[key] + (target[key] - start[key]) * fraction
            self.send(command)
            if fraction == 1:
                current = self.positions()
                unsettled = [key for key in moving_joints
                             if not math.isclose(current[key], target[key], rel_tol=0.0, abs_tol=tolerance)]
                if not unsettled:
                    return
                if elapsed >= seconds + timeout:
                    detail = ', '.join(f'{key} target={target[key]:.2f}, measured={current[key]:.2f}'
                                       for key in unsettled)
                    raise TimeoutError(f'Robot did not reach the requested joint target: {detail}')
            self.sleep(self.period)

    def snap(self):
        settings = self.config['snap']
        anchor = self.positions()
        # Validate both extrema before the first snap movement.
        for joint in settings['joints']:
            if joint in self.robot.joint_limits:
                low, high = self.robot.joint_limits[joint]
                if anchor[joint] - settings['angle_degrees'] < low or anchor[joint] + settings['angle_degrees'] > high:
                    raise ValueError(f'Snap amplitude exceeds configured limits: {joint}')
        self.emit({'event': 'snap_start', 'repetitions': settings['repetitions'],
                   'angle_degrees': settings['angle_degrees'], 'joints': settings['joints']})
        for cycle in range(1, settings['repetitions'] + 1):
            for sign in (1, -1, 0):
                offset = sign * settings['angle_degrees']
                target = dict(anchor)
                for joint in settings['joints']:
                    target[joint] += offset
                try:
                    self.move(target, settings['move_seconds'], settings['tolerance_degrees'],
                              settings['settle_timeout_seconds'], moving_joints=settings['joints'])
                    self.hold(settings['pause_seconds'], target=target)
                except (Stopped, Preempted):
                    raise
                except Exception as error:
                    raise RuntimeError(f"Wrist snap {cycle}/{settings['repetitions']}, offset {offset:+g} deg: "
                                       f"{type(error).__name__}: {error}") from error
            self.emit({'event': 'snap_progress', 'cycle': cycle, 'repetitions': settings['repetitions']})
        self.emit({'event': 'snap_end'})

    def run(self, plan, source='list'):
        remaining = list(plan)
        index, total = 0, len(remaining)
        while remaining:
            task, timeout = remaining.pop(0)
            index += 1
            try:
                self.checkpoint()
                self.predictor.reset()  # Drop queued actions from the previous instruction.
                self.emit({'event': 'task_start', 'task': task, 'index': index, 'total': total, 'source': source})
                started = self.clock()
                hold_target = self.positions()
                waiting_for_chunk = False
                first_crossed = None
                completion_reason = "progress"
                while True:
                    tick_started = self.clock()
                    self.checkpoint()
                    if self.clock() - started >= timeout:
                        self.emit({'event': 'task_end', 'index': index, 'reason': 'timeout'})
                        return 'timeout'
                    if first_crossed is not None and self.clock() - first_crossed >= self.config['completion']['grace_seconds']:
                        completion_reason = 'completion_grace'
                        break
                    observation = self.robot.observe()
                    action, progress = self.predictor.predict(observation, task)
                    if hasattr(self.predictor, 'drain_metrics'):
                        for sample in self.predictor.drain_metrics():
                            self.emit({'event': 'inference_stats', 'index': index, **sample,
                                       'overlap_seconds': sample['overlap_steps'] / self.config['fps']})
                    self.checkpoint()
                    if self.clock() - started >= timeout:
                        self.emit({'event': 'task_end', 'index': index, 'reason': 'timeout'})
                        return 'timeout'
                    if action is None:
                        if not waiting_for_chunk:
                            # The last requested target may have been clamped by
                            # the robot. Hold its measured pose, not that target.
                            hold_target = self.positions(observation)
                            waiting_for_chunk = True
                        self.send(hold_target)
                        self.tick(tick_started)
                        continue
                    progress = float(progress)
                    if not math.isfinite(progress) or not 0 <= progress <= 1:
                        raise ValueError('Model progress must be finite and within [0, 1]')
                    # Progress and actions originate from the same new-chunk forward pass.
                    # Cached actions never count as another completion observation.
                    now = self.clock()
                    if first_crossed is not None and now - first_crossed >= self.config['completion']['grace_seconds']:
                        completion_reason = 'completion_grace'
                        break
                    if self.predictor.chunk_generated:
                        self.emit({'event': 'progress', 'progress': progress, 'index': index, 'task': task})
                        if progress > self.config['completion']['progress_threshold']:
                            if first_crossed is not None:
                                break  # Confirmation chunk is not sent to the robot.
                            first_crossed = getattr(self.predictor, 'progress_predicted_at', None)
                            if first_crossed is None:
                                first_crossed = now
                            if hasattr(self.predictor, 'finish_chunk_before_recheck'):
                                self.predictor.finish_chunk_before_recheck()
                            self.emit({'event': 'completion_pending', 'index': index,
                                       'seconds': self.config['completion']['grace_seconds']})
                    if first_crossed is not None and self.clock() - first_crossed >= self.config['completion']['grace_seconds']:
                        completion_reason = 'completion_grace'
                        break
                    self.send(action)
                    waiting_for_chunk = False
                    if hasattr(self.predictor, 'action_sent'):
                        self.predictor.action_sent()
                    hold_target = dict(action)
                    self.tick(tick_started)
                self.predictor.reset()  # Discard speculative work before stirring/transition.
                if task == INSERT and remaining and remaining[0][0] == RETRIEVE:
                    self.snap()
                self.emit({'event': 'task_end', 'index': index, 'reason': completion_reason,
                           'seconds': round(self.clock() - started, 3)})
            except Preempted as command:
                self.emit({'event': 'task_end', 'index': index, 'reason': 'preempted'})
                remaining, source, index, total = [(command.task, command.seconds)], 'manual', 0, 1
        return 'complete'
