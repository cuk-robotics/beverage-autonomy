"""Transfer the same SO-101 pair between PCs without opening devices."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from src.common.io import project_path
from src.inference.config import load_config, load_hardware, validate_hardware


DEFAULT_CONFIG = 'configs/inference/pipeline-rollout.json'
CAMERAS = ('left_wrist', 'right_wrist', 'top')


def calibration_names(robot_id):
    if robot_id in ('.', '..') or any(char in robot_id for char in '/\\:'):
        raise ValueError('Robot ID must be a file-name component')
    return [f'{robot_id}_{side}.json' for side in ('left', 'right')]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def checksums(files):
    return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as output:
        try:
            output.write(content)
            output.flush()
        except OSError:
            output.close()
            path.unlink()
            raise


def export_device(options):
    hardware = load_hardware(load_config(options.config))
    calibration_dir = project_path(hardware['calibration_dir'])
    files = {f'calibration/{name}': (calibration_dir / name).read_bytes()
             for name in calibration_names(hardware['id'])}
    hardware['calibration_dir'] = 'calibration'
    files['hardware-rollout.json'] = json_bytes(hardware)
    manifest = {'version': 1, 'sha256': checksums(files)}
    archive_bytes = io.BytesIO()
    with ZipFile(archive_bytes, 'w', compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr('manifest.json', json_bytes(manifest))
    write_new(options.bundle, archive_bytes.getvalue())
    print(f'Device bundle saved locally: {options.bundle}')


def load_bundle(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if manifest['version'] != 1:
            raise ValueError('Unsupported device bundle version')
        profile_data = archive.read('hardware-rollout.json')
        hardware = validate_hardware(json.loads(profile_data))
        calibration = {f'calibration/{name}': archive.read(f'calibration/{name}')
                       for name in calibration_names(hardware['id'])}
    files = {**calibration, 'hardware-rollout.json': profile_data}
    if checksums(files) != manifest['sha256']:
        raise ValueError('Device bundle checksum mismatch')
    return hardware, calibration


def import_device(options):
    hardware, calibration = load_bundle(options.bundle)
    ports = (options.left_port.strip().upper(), options.right_port.strip().upper())
    camera_indices = (options.left_wrist, options.right_wrist, options.top)
    if not all(ports) or len(set(ports)) != 2:
        raise ValueError('The two follower ports must be nonempty and distinct')
    if min(camera_indices) < 0 or len(set(camera_indices)) != 3:
        raise ValueError('Camera indices must be nonnegative and distinct')
    if set(hardware['cameras']) != set(CAMERAS):
        raise ValueError('Device bundle must have left_wrist, right_wrist and top cameras')
    hardware['left_port'], hardware['right_port'] = ports
    for name, index in zip(CAMERAS, camera_indices, strict=True):
        hardware['cameras'][name]['index_or_path'] = index
    hardware['calibration_dir'] = 'configs/local/calibration'
    hardware = validate_hardware(hardware)

    local = project_path('configs/local')
    if not local.is_relative_to(project_path('.')):
        raise ValueError('configs/local must resolve within the project')
    profile_path = project_path(load_config(DEFAULT_CONFIG)['hardware_config'])
    if profile_path != local / 'hardware-rollout.json':
        raise ValueError('Shared rollout profile must use configs/local/hardware-rollout.json')
    files = {local / name: data for name, data in calibration.items()}
    if profile_path.exists():
        if validate_hardware(json.loads(profile_path.read_bytes())) != hardware:
            raise FileExistsError(f'Existing device settings differ: {profile_path}')
    else:
        files[profile_path] = json_bytes(hardware)

    pending = []
    for path, content in files.items():
        if not path.is_relative_to(local) or not path.resolve().is_relative_to(local):
            raise ValueError(f'Device path must be inside configs/local: {path}')
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f'Existing calibration differs: {path}')
        else:
            pending.append((path, content))
    for path, content in pending:
        write_new(path, content)
    print(f'Device settings ready: {profile_path}')
    print('Existing follower calibration is verified. No devices were opened.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    export = commands.add_parser('export', help='Save the local device settings and calibration in a private ZIP')
    export.add_argument('--config', default=DEFAULT_CONFIG)
    export.add_argument('--bundle', type=Path, default=Path('.cache/rollout-device.zip'))
    restore = commands.add_parser('import', help='Apply the bundle with the destination PC port and camera IDs')
    restore.add_argument('--bundle', type=Path, default=Path('.cache/rollout-device.zip'))
    for arm in ('left', 'right'):
        restore.add_argument(f'--{arm}-port', required=True)
    for camera in ('left-wrist', 'right-wrist', 'top'):
        restore.add_argument(f'--{camera}', type=int, required=True)
    options = parser.parse_args(argv)
    try:
        if options.mode == 'export':
            export_device(options)
        else:
            import_device(options)
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f'Device setup failed: {error}\n')
    return 0
