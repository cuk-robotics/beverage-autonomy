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


def resolve_policy_assets(config, *, metadata_only=False):
    """Resolve a policy URL/ID or local export, reusing complete cached assets first.

    Metadata checks fetch only config.json. Full loads also require processor
    state files, so a metadata-only cache is never mistaken for a full model.
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    source = config['source']
    local = project_path(source)
    if local.is_dir():
        return local
    repo, kind = hub_reference(source)
    if kind != 'model':
        raise ValueError('Inference requires a model repository, not a dataset')
    options = dict(repo_id=repo, revision=config.get('revision', 'main'),
                   cache_dir=str(project_path(config['cache_dir'])) if config.get('cache_dir') else None)

    def complete(root):
        import json
        required = ['config.json', 'model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json']
        if not all((root / name).is_file() for name in required):
            return False
        for filename in ('policy_preprocessor.json', 'policy_postprocessor.json'):
            processor = json.loads((root / filename).read_text(encoding='utf-8'))
            for step in processor.get('steps', []):
                state = step.get('state_file')
                if state:
                    target = (root / state).resolve()
                    # Hub cache files may be links to blobs outside the snapshot.
                    # Validate the relative filename before following those links.
                    parts = PurePosixPath(state.replace('\\', '/'))
                    if parts.is_absolute() or '..' in parts.parts or ':' in state:
                        raise ValueError(f'Invalid processor state filename: {state}')
                    if not target.is_file():
                        return False
        return True

    # Immutable revisions avoid metadata checks on every process restart. A
    # branch such as main is resolved online unless offline mode is requested.
    revision = options['revision']
    pinned = len(revision) == 40 and all(char in '0123456789abcdef' for char in revision.lower())
    offline = config.get('local_files_only', False)
    if pinned or offline:
        try:
            root = Path(hf_hub_download(filename='config.json', local_files_only=True, **options)).parent
            if metadata_only or complete(root):
                return root
        except LocalEntryNotFoundError:
            pass
        if offline:
            raise FileNotFoundError(f'Model cache incomplete for {repo}@{revision}; set model.local_files_only=false for the first download')
    if metadata_only:
        return Path(hf_hub_download(filename='config.json', local_files_only=offline, **options)).parent
    root = Path(snapshot_download(allow_patterns=['*.json', '*.safetensors'], local_files_only=offline, **options))
    if not complete(root):
        raise FileNotFoundError(f'Incomplete policy export in {root}')
    return root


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
