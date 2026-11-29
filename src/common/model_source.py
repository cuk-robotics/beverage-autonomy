"""Resolve local and Hugging Face model exports, including safe 7z extraction."""
from pathlib import Path, PurePosixPath
import subprocess
from urllib.parse import urlparse
from src.common.io import project_path

def hub_reference(value, default_type='model'):
    if value.startswith('https://'):
        parsed = urlparse(value)
        if parsed.netloc != 'huggingface.co':
            raise ValueError('Expected a huggingface.co link or a local model directory')
        parts = parsed.path.strip('/').split('/')
        kind = 'dataset' if parts[0] == 'datasets' else 'model'
        if kind == 'dataset':
            parts = parts[1:]
        if len(parts) < 2:
            raise ValueError('Expected owner/repository')
        return '/'.join(parts[:2]), kind
    if len(value.split('/')) != 2 or '..' in value:
        raise ValueError('Expected owner/repository')
    return value, default_type


def safe_archive_members(listing):
    members = listing.splitlines()
    if not members:
        raise ValueError('Empty model archive')
    for member in members:
        normalized = member.replace('\\', '/')
        path = PurePosixPath(normalized)
        if path.is_absolute() or '..' in path.parts or ':' in normalized:
            raise ValueError(f'Unsafe model archive member: {member}')
    return members


def resolve_model(config):
    source = config['source']
    local = project_path(source)
    if local.is_dir():
        return local, {'source': str(local)}
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    repo, kind = hub_reference(source)
    revision = HfApi().repo_info(repo, repo_type=kind, revision=config.get('revision', 'main')).sha
    record = dict(source=source, repo_id=repo, repo_type=kind, revision=revision)
    if not config.get('archive'):
        root = Path(snapshot_download(repo, repo_type=kind, revision=revision))
    else:
        cache = project_path(config['cache_dir']) / repo
        archive = Path(hf_hub_download(repo, config['archive'], repo_type=kind,
                                      revision=revision, local_dir=cache))
        # Extract into a revision-specific directory; never overwrite an existing export.
        root = cache / revision / 'pretrained_model'
        if not (root / '.complete').exists():
            listing = subprocess.check_output(['tar', '-tf', str(archive)], text=True)
            safe_archive_members(listing)
            detailed = subprocess.check_output(['tar', '-tvf', str(archive)], text=True)
            if any(line and line[0] not in '-d' for line in detailed.splitlines()):
                raise ValueError('Model archive links and special files are not supported')
            root.mkdir(parents=True, exist_ok=True)
            subprocess.run(['tar', '-xf', str(archive), '-C', str(root)], check=True)
            (root / '.complete').touch()
    candidates = [p.parent for p in root.rglob('config.json')
                  if (p.parent / 'model.safetensors').is_file()]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one exported policy in {root}, found {len(candidates)}')
    return candidates[0], record
