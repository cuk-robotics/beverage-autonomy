"""Evaluate a saved attention head on its original held-out split; metrics only."""
from pathlib import Path
import logging
import pandas as pd

from src.common.io import read_json, write_json, timestamp_now
from src.common.checkpoints import resolve_run
from src.head.data import ProgressFrames, make_loader, validate_features, close_loader
from src.head.inference import AttentionProgressPredictor
from src.head.training import evaluate


def saved_sources(records):
    """Use recorded revisions, never the current dataset_links or a new split."""
    result = []
    for record in records:
        root = Path(record['root'])
        if not (root / 'meta/info.json').exists():
            raise FileNotFoundError(f'Saved dataset missing: {root} ({record["repo_id"]}@{record["revision"]})')
        episodes = pd.concat([pd.read_parquet(p) for p in sorted((root / 'meta/episodes').rglob('*.parquet'))],
                             ignore_index=True).sort_values('episode_index').to_dict('records')
        result.append(dict(record, info=read_json(root / 'meta/info.json'), episodes=episodes))
    return result


def run_test(config):
    if config['split'] not in ('test', 'validation'):
        raise ValueError('Head testing supports only the saved test or validation split')
    if config['checkpoint'] not in ('best', 'latest'):
        raise ValueError('checkpoint must be best or latest')
    directory = resolve_run(config['run_dir'], config['runs_root'])
    sources = saved_sources(read_json(directory / 'metadata/sources.json'))
    split = read_json(directory / 'metadata/split.json')[config['split']]
    if len(split) != len(sources):
        raise ValueError('Saved sources and episode split do not match')
    predictor = AttentionProgressPredictor.from_pretrained(directory, config['device'], config['checkpoint'])
    model_record = read_json(directory / 'metadata/model_source.json')
    validate_features(sources, predictor.policy, model_record)
    runtime = dict(predictor.runtime, **config, eval_batch_size=config['batch_size'])
    loader = make_loader(ProgressFrames(sources, split, return_uint8=True), runtime)
    try:
        metrics = evaluate(predictor.policy, predictor.preprocessor, predictor.head, loader, runtime)
    finally:
        close_loader(loader)
    reference = read_json(directory / f'{config["checkpoint"]}.json')
    record = dict(run_dir=str(directory), split=config['split'], checkpoint=reference['checkpoint'],
                  selected_step=reference['step'], **metrics)
    output = directory / 'evaluations' / f'{timestamp_now()}.json'
    write_json(output, record)
    logging.info('Head test metrics: %s | saved=%s', record, output)
    return record
