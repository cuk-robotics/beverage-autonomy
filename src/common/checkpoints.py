"""Numeric checkpoints with portable best/latest pointers and bounded retention."""
from pathlib import Path
import shutil

from src.common.io import read_json, write_json


def checkpoint_path(run, reference='best'):
    run = Path(run).resolve()
    record = read_json(run / f'{reference}.json')
    path = (run / record['checkpoint']).resolve()
    valid_name = path.name.isdigit() or path.name in ('best', '.best-next', '.best-previous')
    if path.parent != (run / 'checkpoints').resolve() or not valid_name or not path.is_dir():
        raise ValueError(f'Invalid {reference} checkpoint reference: {path}')
    return path


def write_latest(run, checkpoint, step):
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    if checkpoint.parent != run / 'checkpoints' or not checkpoint.name.isdigit():
        raise ValueError('Checkpoint must be a numeric directory inside this run')
    write_json(run / 'latest.json', dict(step=step, checkpoint=checkpoint.relative_to(run).as_posix()))


def prune_checkpoints(run, keep_last=2):
    """Keep the newest N plus referenced best/latest. Never follow directory links."""
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError('keep_last_checkpoints must be a positive integer')
    run = Path(run).resolve()
    root = run / 'checkpoints'
    if not root.exists():
        return
    entries = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    protected = {p.resolve() for p in entries[-keep_last:]}
    for name in ('best', 'latest'):
        if (run / f'{name}.json').exists():
            protected.add(checkpoint_path(run, name))
    for path in entries:
        target = path.resolve()
        if path.is_symlink() or path.is_junction() or target.parent != root.resolve():
            raise ValueError(f'Unsafe checkpoint directory: {path}')
        if target not in protected:
            shutil.rmtree(target)


def resolve_run(value, root='artifacts/checkpoints/head', reference='best'):
    from src.common.io import project_path
    if value != 'latest':
        run = project_path(value)
        if not run.is_dir():
            raise FileNotFoundError(f'Run directory does not exist: {run}')
        return run
    root = project_path(root)
    if reference not in ('best', 'latest'):
        raise ValueError('reference must be best or latest')
    runs = sorted((p for p in root.iterdir() if p.is_dir() and (p / f'{reference}.json').is_file()), reverse=True) if root.exists() else []
    if not runs:
        raise FileNotFoundError(f'No trained head run in {root}. Run main.py head-train first or specify --run-dir.')
    return runs[0]


def save_head_checkpoint(run, step, head, training_state):
    import torch
    path = Path(run) / 'checkpoints' / f'{step:06d}'
    path.mkdir(parents=True, exist_ok=True)
    if (path / 'training_state/training_step.json').exists():
        # Validation can promote an already-saved step to best without rewriting
        # published weights (important for readers and Windows file handles).
        write_latest(run, path, step)
        return path
    # A pointer is published only after every component has been written.
    head.save_pretrained(path / 'head')
    state_dir = path / 'training_state'
    state_dir.mkdir(exist_ok=True)
    torch.save(training_state, state_dir / 'state.pt.tmp')
    (state_dir / 'state.pt.tmp').replace(state_dir / 'state.pt')
    write_json(state_dir / 'training_step.json', {'step': step})
    write_latest(run, path, step)
    return path
