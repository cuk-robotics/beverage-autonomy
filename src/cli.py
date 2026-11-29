"""Mode-specific configuration and lazy dispatch for all project commands."""
import argparse
import json
import logging
import sys

from src.common.io import project_path, read_json


def build_parser():
    parser = argparse.ArgumentParser(description='SmolVLA / attention progress head project')
    commands = parser.add_subparsers(dest='mode', required=True)
    smol = commands.add_parser('smolvla-train', help='Train the action policy only')
    smol.add_argument('--config', default='configs/smolvla/train.json')
    smol.add_argument('--resume-timestamp')
    smol.add_argument('--prepare-data', action='store_true', help='Download/merge the configured dataset links first')
    smol.add_argument('--check', action='store_true', help='Validate configuration, data and splits without training')
    smol.add_argument('--list-tasks', action='store_true')
    head = commands.add_parser('head-train', help='Train only the attention progress head')
    head.add_argument('--config', default='configs/head/train.json')
    head.add_argument('--model-source', help='Local pretrained_model directory, Hugging Face repo ID or URL')
    head.add_argument('--model-revision', help='Hugging Face model commit or branch (defaults to main with --model-source)')
    head.add_argument('--check', action='store_true', help='Download metadata/model and validate compatibility without training')
    test = commands.add_parser('head-test', help='Evaluate a saved head on its recorded held-out split')
    test.add_argument('--config', default='configs/head/test.json')
    test.add_argument('--run-dir', help='Override test.run_dir; otherwise use the configured run or latest trained run')
    test.add_argument('--checkpoint', choices=['best', 'latest'])
    visualize = commands.add_parser('head-visualize', help='Plot five complete test episodes per task')
    visualize.add_argument('--config', default='configs/head/visualize.json')
    visualize.add_argument('--run-dir')
    visualize.add_argument('--checkpoint', choices=['best', 'latest'])
    visualize.add_argument('--videos-only', action='store_true', help='Export videos from cached predictions without inference')
    visualize.add_argument('--visualization-dir', help='Saved visualization directory for --videos-only (default: latest)')
    combine = commands.add_parser('combine-models', help='Package a SmolVLA policy and its best progress head')
    combine.add_argument('--smolvla', required=True, help='SmolVLA run (select best), checkpoint or pretrained_model directory')
    combine.add_argument('--head-run', '--head', dest='head_run', required=True,
                         help='Head run (select best), numeric checkpoint or head directory')
    combine.add_argument('--output', required=True, help='New combined model directory')
    commands.add_parser('datasets', add_help=False, help='Download, merge or verify datasets (datasets --help)')
    commands.add_parser('rollout', add_help=False, help='Run the progress-driven robot pipeline')
    commands.add_parser('prepare-model', add_help=False, help='Download/cache the configured Hugging Face policy')
    commands.add_parser('rollout-device', add_help=False, help='Transfer device setup between PCs')
    commands.add_parser('voice', add_help=False, help='Voice order server (voice phone --help)')
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    log_options = {'level': logging.INFO, 'format': '%(asctime)s %(levelname)s %(message)s'}
    if argv and argv[0] in ('rollout', 'voice'):
        from src.common.console import StatusLogHandler
        log_options['handlers'] = [StatusLogHandler()]
    logging.basicConfig(**log_options)
    try:
        if argv and argv[0] == 'rollout-device':
            from src.inference.device_setup import main as device_main
            return device_main(argv[1:])
        if argv and argv[0] == 'prepare-model':
            from src.inference.runtime import prepare
            return prepare(argv[1:])
        if argv and argv[0] == 'rollout':
            from src.inference.runtime import run
            return run(argv[1:])
        if argv and argv[0] == 'voice':
            from beverage_voice.cli import main as voice_main
            return voice_main(argv[1:]) or 0
        if argv and argv[0] == 'datasets':
            from src.data.manager import main as dataset_main
            return dataset_main(argv[1:])
        args = build_parser().parse_args(argv)
        if args.mode == 'combine-models':
            from src.combined import export_combined
            print(json.dumps(export_combined(args.smolvla, args.head_run, args.output), ensure_ascii=False, indent=2))
            return 0
        if args.mode == 'smolvla-train':
            from src.smolvla.training import run_training
            return run_training(project_path(args.config), resume_timestamp=args.resume_timestamp,
                                check_only=args.check, list_tasks=args.list_tasks, prepare_data=args.prepare_data)
        config = read_json(project_path(args.config))
        if args.mode == 'head-train':
            if args.model_source:
                config['model'].update(source=args.model_source, revision='main', archive=None)
            if args.model_revision:
                config['model']['revision'] = args.model_revision
            from src.head.training import run
            run(config, check_only=args.check)
        else:
            if args.run_dir:
                config['run_dir'] = args.run_dir
            if args.checkpoint:
                config['checkpoint'] = args.checkpoint
            if args.mode == 'head-visualize':
                if args.videos_only:
                    from src.head.video import resolve_visualization_directory, export_saved_videos
                    directory = resolve_visualization_directory(args.visualization_dir, config['output_dir'])
                    print(json.dumps(export_saved_videos(directory, config), ensure_ascii=False, indent=2))
                else:
                    from src.head.visualization import run_visualization
                    result = run_visualization(config)
                    print(json.dumps({'output_dir': result['output_dir'], 'checkpoint': result['checkpoint'],
                          'per_task': {k: {key: value for key, value in values.items() if key != 'samples'}
                                       for k, values in result['per_task'].items()}}, ensure_ascii=False, indent=2))
            else:
                from src.head.evaluation import run_test
                print(json.dumps(run_test(config), ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        logging.info('Interrupted')
        return 130
    except Exception:
        logging.exception('Project command failed')
        return 1
