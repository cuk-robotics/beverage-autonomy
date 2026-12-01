"""JSON configuration, episode splits and run artifacts for official LeRobot policies."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import draccus
import numpy as np
import pandas as pd

from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # registers policy type

from src.data.manager import validate_dataset
from src.smolvla.task_loss import TaskLossTracker, format_task_losses
from src.common.io import PROJECT, project_path, timestamp_now, read_json, write_json
from src.common.checkpoints import write_latest, prune_checkpoints

SUPPORTED_MODELS = ("smolvla",)


def validate_resume_policy(cfg, saved):
    from lerobot.configs import PreTrainedConfig
    if cfg.policy.type != saved["policy"]["type"]:
        raise ValueError("체크포인트와 선택한 모델 종류가 다릅니다.")
    previous = draccus.encode(draccus.decode(PreTrainedConfig, saved["policy"]))
    current = draccus.encode(cfg.policy)
    runtime_fields = {"device", "use_amp", "pretrained_path", "pretrained_revision", "push_to_hub",
                      "repo_id", "private", "tags", "license", "input_features", "output_features"}
    changed = [key for key in current if key not in runtime_fields
               and not key.startswith(("optimizer_", "scheduler_")) and current[key] != previous.get(key)]
    if changed:
        raise ValueError(f"체크포인트와 정책 설정이 달라 재개할 수 없습니다: {sorted(changed)}")
    if cfg.rename_map != saved.get("rename_map", {}) or cfg.seed != saved.get("seed"):
        raise ValueError("재개 시 rename_map과 seed는 체크포인트와 같아야 합니다.")


@dataclass
class CollectionConfig:
    catalog_path: str = "datasets/catalog.json"
    task_ids: list[int] | None = None
    task_id_descriptions: dict[str, str] | None = None  # Documentation only; task_ids controls selection.
    split_seed: int = 1000
    validation_seed: int = 2000
    eval_batch_size: int = 8
    eval_num_workers: int = 0
    batch_video_decode: bool = True
    batch_video_max_gap_frames: int = 2
    save_best: bool = True
    keep_last_checkpoints: int = 2
    links_file: str = "configs/data/dataset_links.json"


@dataclass
class JSONTrainConfig(TrainPipelineConfig):
    def _resolve_pretrained_from_cli(self):
        # JSON is authoritative. The official implementation reads sys.argv here.
        return None


def validate_timestamp(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}_\d{6}_\d{6}", value):
        raise ValueError("--resume-timestamp에는 YYYYMMDD_HHMMSS_ffffff 형식의 폴더 이름을 지정하세요.")
    datetime.strptime(value, "%Y%m%d_%H%M%S_%f")


def latest_checkpoint(run_dir: Path) -> Path:
    candidates = []
    directory = run_dir / "checkpoints"
    if directory.is_dir():
        for path in directory.iterdir():
            if not path.is_dir() or not path.name.isdigit():
                continue
            required = ("training_state/training_step.json", "pretrained_model/config.json",
                        "run/data.json", "run/split.json", "run/resolved_config.json", "run/normalization_stats.json")
            if not all((path / item).is_file() for item in required):
                continue
            if not any((path / "pretrained_model" / item).is_file() for item in ("model.safetensors", "model.safetensors.index.json")):
                continue
            try:
                step = int(read_json(path / "training_state/training_step.json")["step"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            candidates.append((step, path))
    if not candidates:
        raise ValueError(f"이 타임스탬프에 재개 가능한 체크포인트가 없습니다: {run_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]


def resolve_best_reference(run_dir: Path, best: dict) -> dict:
    """Resolve legacy best copies or a numeric checkpoint without copying weights."""
    run_dir = Path(run_dir).resolve()
    checkpoint_root = run_dir / "checkpoints"
    # Prefer the original numeric checkpoint: old `best` copies can be stale.
    candidates = sorted(p for p in checkpoint_root.iterdir() if p.is_dir() and p.name.isdigit())
    recorded = best.get("checkpoint")
    if recorded:
        candidates.append(run_dir / recorded)
    # Preserve compatibility with old runs and interrupted folder replacements.
    candidates.extend(checkpoint_root / name for name in ("best", ".best-next", ".best-previous"))
    for candidate in candidates:
        if candidate.resolve().parent != checkpoint_root.resolve():
            continue
        try:
            step = read_json(candidate / "training_state/training_step.json")["step"]
            model_dir = candidate / "pretrained_model"
            has_weights = any((model_dir / name).is_file()
                              for name in ("model.safetensors", "model.safetensors.index.json"))
            if step == best["step"] and (model_dir / "config.json").is_file() and has_weights:
                return {**best, "checkpoint": candidate.relative_to(run_dir).as_posix()}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"베스트 {best['step']}스텝 체크포인트를 찾을 수 없습니다: {run_dir}")


def write_best_reference(run_dir: Path, best: dict) -> bool:
    """A locked convenience pointer must not abort an already-saved training run."""
    for attempt in range(6):
        try:
            write_json(Path(run_dir) / "best.json", best)
            return True
        except PermissionError as exc:
            if attempt == 5:
                logging.warning("best.json 갱신 실패로 학습을 중단하지 않습니다. "
                                "베스트는 %s이며 체크포인트 run/best.json에 기록되어 있습니다: %s",
                                best["checkpoint"], exc)
                return False
            time.sleep(0.1 * 2 ** attempt)
    return False


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return value


def load_config(path: Path, resume_timestamp: str | None = None, model_name: str | None = None):
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("학습 JSON 최상위 값은 객체여야 합니다.")
    payload = copy.deepcopy(raw)
    model_config = payload.pop("model_config", None)
    model = None
    if model_config is not None:
        if not isinstance(model_config, str) or not model_config.strip():
            raise ValueError("model_config에는 모델 JSON 파일 경로를 지정하세요.")
        model_path = Path(model_config).expanduser()
        if not model_path.is_absolute():
            model_path = path.resolve().parent / model_path
        model = read_json(model_path)
        training_policy = payload.get("policy", {})
        if not isinstance(model, dict) or not isinstance(training_policy, dict):
            raise ValueError("모델 JSON과 학습 JSON의 policy는 객체여야 합니다.")
        duplicated = set(model) & set(training_policy)
        if duplicated:
            raise ValueError(f"모델/학습 JSON에 중복된 policy 설정이 있습니다. 한쪽에만 지정하세요: {sorted(duplicated)}")
        payload["policy"] = {**model, **training_policy}
    collection_payload = payload.pop("collection", {})
    if isinstance(collection_payload, dict):
        for legacy_key in ("resume_checkpoint", "resume_timestamp"):
            if collection_payload.pop(legacy_key, None) is not None:
                raise ValueError(f"collection.{legacy_key} 대신 main.py smolvla-train --resume-timestamp로 실행 폴더의 타임스탬프를 지정하세요.")
    collection = draccus.decode(CollectionConfig, collection_payload)
    # Decode with the official dataclasses: unknown fields and invalid types are rejected.
    cfg = draccus.decode(JSONTrainConfig, payload)
    if cfg.policy is None or cfg.policy.type not in SUPPORTED_MODELS:
        raise ValueError(f"지원하는 policy.type: {SUPPORTED_MODELS}")
    if model_name is not None and cfg.policy.type != model_name:
        raise ValueError(f"--model={model_name}과 JSON policy.type={cfg.policy.type}이 다릅니다.")
    output_root = project_path(cfg.output_dir or "artifacts/checkpoints/smolvla")
    # A resolved checkpoint config contains the concrete run directory.
    if re.fullmatch(r"\d{8}_\d{6}_\d{6}", output_root.name) and any(
            (output_root / name).is_file() for name in ('metadata/resolved_config.json', 'resolved_config.json')):
        output_root = output_root.parent
    cfg.resume = resume_timestamp is not None
    if cfg.resume:
        validate_timestamp(resume_timestamp)
    run_timestamp = resume_timestamp if cfg.resume else timestamp_now()
    cfg.output_dir = output_root / run_timestamp
    cfg._output_root = output_root
    cfg._run_timestamp = run_timestamp
    cfg._config_timestamp = timestamp_now() if cfg.resume else run_timestamp
    cfg._source_training_config = copy.deepcopy(raw)
    cfg._source_model_config = copy.deepcopy(model)
    if cfg.dataset.root is not None:
        cfg.dataset.root = str(project_path(cfg.dataset.root))
    if cfg.policy.pretrained_path and project_path(cfg.policy.pretrained_path).exists():
        cfg.policy.pretrained_path = project_path(cfg.policy.pretrained_path)
    elif cfg.policy.pretrained_path:
        if Path(cfg.policy.pretrained_path).is_absolute():
            raise FileNotFoundError(f"로컬 모델 경로가 없습니다: {cfg.policy.pretrained_path}")
        # A Hub ID must keep forward slashes on Windows (Path.__str__ uses backslashes).
        cfg.policy.pretrained_path = str(cfg.policy.pretrained_path).replace("\\", "/")
    if cfg.resume:
        checkpoint = latest_checkpoint(cfg.output_dir)
        saved_step = read_json(checkpoint / "training_state/training_step.json")["step"]
        if cfg.steps <= saved_step:
            raise ValueError(f"steps({cfg.steps})는 저장된 스텝({saved_step})보다 커야 합니다.")
        saved = read_json(checkpoint / "pretrained_model/train_config.json")
        validate_resume_policy(cfg, saved)
        # Preserve the saved optimizer/scheduler if the user relies on policy presets.
        if cfg.use_policy_training_preset:
            from lerobot.optim import OptimizerConfig, LRSchedulerConfig
            cfg.optimizer = draccus.decode(OptimizerConfig, saved["optimizer"])
            cfg.scheduler = draccus.decode(LRSchedulerConfig, saved["scheduler"])
        cfg.checkpoint_path = checkpoint
        cfg.policy.pretrained_path = checkpoint / "pretrained_model"
    return cfg, collection


class TrainingRun:
    def __init__(self, cfg, collection: CollectionConfig):
        self.options = collection
        self.output_root = cfg._output_root
        self.run_timestamp = cfg._run_timestamp
        self.config_timestamp = cfg._config_timestamp
        self.source_training_config = cfg._source_training_config
        self.source_model_config = cfg._source_model_config
        catalog = read_json(project_path(collection.catalog_path))
        merged = catalog.get("merged")
        if not merged:
            raise ValueError("catalog에 통합 데이터셋이 없습니다. 먼저 다운로드/병합을 실행하세요.")
        self.root = Path(merged["root"]).resolve()
        if cfg.dataset.root and Path(cfg.dataset.root).resolve() != self.root:
            raise ValueError("dataset.root가 catalog의 통합 경로와 다릅니다.")
        if cfg.dataset.repo_id != merged["repo_id"]:
            raise ValueError("dataset.repo_id가 catalog의 통합 ID와 다릅니다.")
        cfg.dataset.root = str(self.root)
        self.info = read_json(self.root / "meta/info.json")
        self.tasks = pd.read_parquet(self.root / "meta/tasks.parquet")
        # New tasks and reordered IDs must use the current dataset's instructions in logs.
        descriptions = {str(int(row["task_index"])): str(name) for name, row in self.tasks.iterrows()}
        descriptions.update(collection.task_id_descriptions or {})
        self.options.task_id_descriptions = descriptions
        self.episodes = pd.concat([pd.read_parquet(p) for p in sorted((self.root / "meta/episodes").rglob("*.parquet"))], ignore_index=True).sort_values("episode_index")
        self.episode_rows = {int(row["episode_index"]): row for row in self.episodes.to_dict("records")}
        provenance_path = self.root / "meta/collection_provenance.json"
        self.provenance = read_json(provenance_path) if provenance_path.exists() else {"episodes": []}
        self.origins = {int(ep["episode_index"]): ep for ep in self.provenance["episodes"]}
        self.paired_sources = {}
        registered = set(catalog.get("sources", {}))
        for source in catalog.get("sources", {}).values():
            pairs = sorted(set(source.get("provenance", {}).get("paired_datasets", {}).values()))
            if len(registered.intersection(pairs)) > 1:
                for repo in pairs:
                    self.paired_sources[repo] = "paired:" + digest(pairs)
        self.data_record = {"root": str(self.root), "repo_id": merged["repo_id"],
                            "fingerprint": merged["fingerprint"], "sources": self.provenance.get("sources", []),
                            "info_sha256": digest(self.info), "provenance_sha256": digest(self.provenance)}
        self.split = self.make_split(cfg)
        self.best = None
        self.output = None
        if cfg.resume:
            saved_split = read_json(cfg.checkpoint_path / "run/split.json")
            if saved_split != self.split or read_json(cfg.checkpoint_path / "run/data.json") != self.data_record:
                raise ValueError("체크포인트와 데이터/작업 선택/분할이 달라 재개할 수 없습니다.")
            self.split = saved_split
            saved_best = cfg.checkpoint_path / "run/best.json"
            self.best = read_json(saved_best) if saved_best.exists() else None

    def task_listing(self):
        result = []
        for name, row in self.tasks.iterrows():
            result.append({"task_id": int(row["task_index"]), "task": str(name),
                           "episodes": sum(name in ep["tasks"] for ep in self.episode_rows.values())})
        return result

    def make_split(self, cfg):
        valid = set(int(i) for i in self.tasks["task_index"])
        requested = self.options.task_ids
        if requested is not None and (not requested or any(type(i) is not int or i not in valid for i in requested)):
            raise ValueError(f"task_ids에는 유효한 작업 번호를 지정하세요: {sorted(valid)}")
        ids = sorted(valid if requested is None else set(requested))
        names = {str(name) for name, row in self.tasks.iterrows() if int(row["task_index"]) in ids}
        allowed = set(self.episode_rows) if cfg.dataset.episodes is None else set(cfg.dataset.episodes)
        if not allowed.issubset(self.episode_rows):
            raise ValueError("dataset.episodes에 존재하지 않는 에피소드가 있습니다.")
        # One physical demonstration (including variants) is an indivisible split unit.
        units = {}
        demo_parents = {}
        def demo_find(key):
            demo_parents.setdefault(key, key)
            if demo_parents[key] != key:
                demo_parents[key] = demo_find(demo_parents[key])
            return demo_parents[key]
        selected_rows = []
        for ep_id, row in self.episode_rows.items():
            if ep_id not in allowed or not set(row["tasks"]) & names:
                continue
            origin = self.origins.get(ep_id, {})
            identity = (origin.get("source_dataset_id", self.data_record["repo_id"]), origin.get("source_episode_index", ep_id))
            if origin.get("input_repo_id") in self.paired_sources:
                paired = (self.paired_sources[origin["input_repo_id"]], origin.get("input_episode_index", ep_id))
                demo_parents[demo_find(paired)] = demo_find(identity)
            else:
                demo_find(identity)
            group = (tuple(sorted(row["tasks"])), origin.get("input_repo_id", self.data_record["repo_id"]), origin.get("condition") or "unspecified")
            selected_rows.append((identity, group, ep_id))
        for identity, group, ep_id in selected_rows:
            unit = units.setdefault(demo_find(identity), {"episodes": [], "groups": set()})
            unit["episodes"].append(ep_id)
            unit["groups"].add(group)
        # Connect strata sharing the same demonstration, so variants never leak across splits.
        parents = {}
        def find(group):
            parents.setdefault(group, group)
            if parents[group] != group:
                parents[group] = find(parents[group])
            return parents[group]
        for unit in units.values():
            groups = sorted(unit["groups"])
            for group in groups:
                parents[find(group)] = find(groups[0])
        grouped = {}
        for identity, unit in units.items():
            grouped.setdefault(find(sorted(unit["groups"])[0]), []).append((identity, unit["episodes"]))
        rng = random.Random(self.options.split_seed)
        train, validation, groups_record = [], [], []
        for group, group_units in sorted(grouped.items()):
            group_units.sort(key=lambda item: str(item[0]))
            rng.shuffle(group_units)
            count = min(len(group_units)-1, math.ceil(len(group_units) * cfg.dataset.eval_split)) if cfg.dataset.eval_split else 0
            if len(group_units) == 1 and cfg.dataset.eval_split:
                logging.warning("단일 시연 그룹은 학습에만 사용합니다: %s", group)
            val_eps = sorted(ep for _, eps in group_units[:count] for ep in eps)
            train_eps = sorted(ep for _, eps in group_units[count:] for ep in eps)
            train.extend(train_eps)
            validation.extend(val_eps)
            groups_record.append({"group": json_value(group), "train": train_eps, "validation": val_eps})
        if not train:
            raise ValueError("선택된 학습 에피소드가 없습니다.")
        if self.options.save_best and (cfg.dataset.eval_split <= 0 or cfg.eval_steps <= 0 or not validation):
            raise ValueError("save_best=true에는 검증 에피소드와 양수 eval_steps/eval_split이 필요합니다.")
        return {"task_ids": ids, "split_seed": self.options.split_seed, "eval_split": cfg.dataset.eval_split,
                "validation_seed": self.options.validation_seed, "max_eval_samples": cfg.max_eval_samples,
                "train": sorted(train), "validation": sorted(validation), "groups": groups_record}

    def validate(self, cfg):
        validate_dataset(self.root, deep=False)
        self.configure(cfg)

    def configure(self, cfg):
        if cfg.dataset.streaming:
            raise ValueError("로컬 에피소드 분리 학습은 dataset.streaming=false여야 합니다.")
        if cfg.job.is_remote:
            raise ValueError("이 진입점은 로컬/Accelerate 실행용입니다. job.target=local을 사용하세요.")
        if cfg.reward_model is not None:
            raise ValueError("정책 학습에서 reward_model은 사용할 수 없습니다.")
        if cfg.steps <= 0 or cfg.batch_size <= 0 or cfg.num_workers < 0:
            raise ValueError("steps/batch_size는 양수, num_workers는 0 이상이어야 합니다.")
        if self.options.eval_batch_size <= 0 or self.options.eval_num_workers < 0:
            raise ValueError('collection.eval_batch_size는 양수, eval_num_workers는 0 이상이어야 합니다.')
        if self.options.batch_video_max_gap_frames < 0:
            raise ValueError('collection.batch_video_max_gap_frames는 0 이상이어야 합니다.')
        if self.options.save_best and not cfg.save_checkpoint:
            raise ValueError("save_best=true이면 save_checkpoint=true가 필요합니다.")
        if self.options.keep_last_checkpoints < 1:
            raise ValueError("keep_last_checkpoints must be positive")
        features = self.info["features"]
        for key in ("observation.state", "action"):
            if features[key]["shape"] != [12]:
                raise ValueError(f"양팔 {key}는 12차원이어야 합니다.")
            capacity = cfg.policy.max_state_dim if key == "observation.state" else cfg.policy.max_action_dim
            if capacity < 12:
                raise ValueError(f"{key} 최대 차원은 12 이상이어야 합니다.")
            names = features[key].get("names", [])
            if len(names) != 12 or not all(n.startswith("left_") for n in names[:6]) or not all(n.startswith("right_") for n in names[6:]):
                raise ValueError(f"{key} 관절 순서는 왼팔 6개 다음 오른팔 6개여야 합니다.")
        if features["action"]["names"] != features["observation.state"]["names"]:
            raise ValueError("state/action 관절 순서가 다릅니다.")
        from lerobot.configs import FeatureType, PolicyFeature
        cameras = {k: v for k, v in features.items() if v["dtype"] in ("video", "image")}
        mapped = dict(sorted((cfg.rename_map.get(k, k), PolicyFeature(FeatureType.VISUAL, (v["shape"][2], *v["shape"][:2]))) for k, v in cameras.items()))
        if len(mapped) != len(cameras):
            raise ValueError("rename_map이 여러 카메라를 같은 이름으로 매핑합니다.")
        inferred = {"observation.state": PolicyFeature(FeatureType.STATE, (12,)), **mapped}
        if cfg.policy.input_features and cfg.policy.input_features != inferred:
            raise ValueError("policy.input_features가 양팔 데이터 또는 rename_map과 일치하지 않습니다. 자동 추론에는 {}를 사용하세요.")
        cfg.policy.input_features = cfg.policy.input_features or inferred
        if cfg.policy.output_features and cfg.policy.output_features != {"action": PolicyFeature(FeatureType.ACTION, (12,))}:
            raise ValueError("policy.output_features는 action 12차원이어야 합니다.")
        cfg.policy.output_features = {"action": PolicyFeature(FeatureType.ACTION, (12,))}
        cfg.validate()

    def normalization_stats(self):
        # Recompute exact numeric train statistics, including quantiles, from raw frames.
        from lerobot.datasets.compute_stats import aggregate_stats
        stats = copy.deepcopy(read_json(self.root / "meta/stats.json"))
        selected = self.episodes[self.episodes.episode_index.isin(self.split["train"])]
        for key in ("observation.state", "action"):
            values = []
            for (chunk, file), group in selected.groupby(["data/chunk_index", "data/file_index"]):
                path = self.root / self.info["data_path"].format(chunk_index=int(chunk), file_index=int(file))
                frames = pd.read_parquet(path, columns=["episode_index", key])
                frames = frames[frames.episode_index.isin(group.episode_index)]
                values.append(np.stack(frames[key].to_list()).astype(np.float64))
            array = np.concatenate(values)
            stats[key] = {"min": array.min(axis=0), "max": array.max(axis=0), "mean": array.mean(axis=0),
                          "std": array.std(axis=0), "count": np.array([len(array)])}
            for q, label in ((.01, "q01"), (.1, "q10"), (.5, "q50"), (.9, "q90"), (.99, "q99")):
                stats[key][label] = np.quantile(array, q, axis=0)
        # Preserve official sampled-image aggregation, restricted to train episodes when available.
        camera_stats = []
        for row in selected.to_dict("records"):
            item = {}
            for column, value in row.items():
                if column.startswith("stats/observation.images.") and value is not None:
                    feature, measure = column[6:].rsplit("/", 1)
                    array = np.asarray(json_value(value), dtype=np.float64)
                    if measure != "count" and array.ndim == 1:
                        array = array.reshape(-1, 1, 1)
                    item.setdefault(feature, {})[measure] = array
            if item:
                camera_stats.append(item)
        if camera_stats:
            stats.update(aggregate_stats(camera_stats))
        return {key: {name: np.asarray(value) for name, value in measurements.items()} for key, measurements in stats.items()}

    def make_datasets(self, cfg):
        from lerobot.datasets.factory import make_dataset
        with preserve_rng(self.options.split_seed):
            train_cfg = copy.deepcopy(cfg)
            train_cfg.dataset.episodes = self.split["train"]
            train_cfg.dataset.eval_split = 0
            train = make_dataset(train_cfg)
            stats = self.normalization_stats()
            # Retain the official ImageNet override when requested.
            if cfg.dataset.use_imagenet_stats:
                for key in train.meta.camera_keys:
                    stats[key] = train.meta.stats[key]
            for source, destination in cfg.rename_map.items():
                if source in stats:
                    stats[destination] = copy.deepcopy(stats[source])
            train.meta.stats = copy.deepcopy(stats)
            validation = None
            if self.split["validation"]:
                val_cfg = copy.deepcopy(train_cfg)
                val_cfg.dataset.episodes = self.split["validation"]
                val_cfg.dataset.image_transforms.enable = False
                validation = make_dataset(val_cfg)
                validation.meta.stats = copy.deepcopy(stats)
            if self.options.batch_video_decode:
                from src.data.batch_video import enable_batch_video
                train = enable_batch_video(train, self.options.batch_video_max_gap_frames)
                if validation is not None:
                    validation = enable_batch_video(validation, self.options.batch_video_max_gap_frames)
            self.stats = json_value(stats)
            if self.output and self.is_main_process:
                write_json(self.output / "metadata/normalization_stats.json", self.stats)
            return train, validation

    def prepare_output(self, cfg, accelerator):
        # All DDP ranks must share the timestamp selected by rank zero.
        if accelerator.num_processes > 1:
            from accelerate.utils import broadcast_object_list
            values = broadcast_object_list([self.run_timestamp, self.config_timestamp], from_process=0)
            self.run_timestamp, self.config_timestamp = values
        cfg._run_timestamp = self.run_timestamp
        cfg._config_timestamp = self.config_timestamp
        cfg.output_dir = self.output_root / self.run_timestamp

    def start(self, cfg, accelerator):
        self.output = Path(cfg.output_dir)
        self.is_main_process = accelerator.is_main_process
        if accelerator.is_main_process:
            self.output.mkdir(parents=True, exist_ok=cfg.resume)
            handler = logging.FileHandler(self.output / "train.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(handler)
            self.file_handler = handler
            self.config_dir = self.output / "configs"
            if cfg.resume:
                self.config_dir = self.config_dir / ("resume_" + self.config_timestamp)
            self.config_dir.mkdir(parents=True, exist_ok=False)
            source_training = copy.deepcopy(self.source_training_config)
            if self.source_model_config is not None:
                # The snapshot remains self-contained even if source file names differ.
                source_training["model_config"] = "model.json"
                write_json(self.config_dir / "model.json", self.source_model_config)
            write_json(self.config_dir / "train.json", source_training)
            if not cfg.resume:
                write_json(self.output / "run.json", {"timestamp": self.run_timestamp,
                    "timezone": "Asia/Seoul", "output_root": str(self.output_root),
                    "mode": "smolvla-train", "status": "training"})
            logging.info("Run timestamp: %s | output: %s", self.run_timestamp, self.output)
            self.refresh_config(cfg)
            write_json(self.output / "metadata/data.json", self.data_record)
            write_json(self.output / "metadata/split.json", self.split)
            # Numeric checkpoints are authoritative; no directory swap on Windows.
            if cfg.resume and self.best:
                self.best = resolve_best_reference(self.output, self.best)
                write_best_reference(self.output, self.best)
        accelerator.wait_for_everyone()

    def refresh_config(self, cfg):
        resolved = cfg.to_dict()
        resolved["collection"] = draccus.encode(self.options)
        write_json(self.output / "metadata/resolved_config.json", resolved)
        write_json(self.config_dir / "resolved_config.json", resolved)

    def record(self, mode, step, metrics):
        if self.output is None:
            return
        values = {key: (None if v is None else float(v) if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)) else str(v)) for key, v in metrics.items()}
        with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"mode": mode, "step": step, **values}, ensure_ascii=False) + "\n")

    def evaluate(self, cfg, policy, dataloader, preprocessor, accelerator, step):
        import torch
        from tqdm import tqdm
        task_losses = TaskLossTracker(self.split["task_ids"], accelerator.device)
        evaluation_start = time.perf_counter()
        waiting_s, compute_s, samples = 0., 0., 0
        policy.eval()
        try:
            with preserve_rng(self.options.validation_seed), torch.no_grad(), accelerator.autocast():
                total, count = 0., 0
                iteration_end = time.perf_counter()
                batches = tqdm(dataloader, desc=f'Validation {step}', unit='batch', leave=False,
                               disable=not accelerator.is_main_process or getattr(self, 'output', None) is None)
                for batch in batches:
                    ready = time.perf_counter()
                    waiting_s += ready - iteration_end
                    task_indices = batch["task_index"]
                    for key, value in batch.items():
                        if key.startswith("observation.images.") and value.dtype == torch.uint8:
                            batch[key] = value.to(torch.float32) / 255.
                    batch = preprocessor(batch)
                    with task_losses.capture(policy, batch, task_indices, accelerator):
                        loss, _ = policy.forward(batch)
                    total += loss.item()
                    count += 1
                    samples += batch['action'].shape[0]
                    iteration_end = time.perf_counter()
                    compute_s += iteration_end - ready
                if not count:
                    raise ValueError("검증 DataLoader가 비어 있습니다.")
                loss = accelerator.reduce(torch.tensor(total/count, device=accelerator.device), reduction="mean").item()
                self.eval_task_losses = task_losses.compute(accelerator)
                timings = accelerator.reduce(torch.tensor([waiting_s, compute_s, count, samples],
                    dtype=torch.float64, device=accelerator.device), reduction='sum').cpu().tolist()
                duration = accelerator.reduce(torch.tensor(time.perf_counter() - evaluation_start,
                    device=accelerator.device), reduction='max').item()
                self.eval_timing_metrics = {'eval_dataloading_s': timings[0] / timings[2],
                    'eval_compute_s': timings[1] / timings[2], 'eval_duration_s': duration,
                    'eval_samples_per_s': timings[3] / duration}
        finally:
            policy.train()
        if not math.isfinite(loss):
            raise FloatingPointError(f"검증 loss가 유한하지 않습니다: {loss}")
        improved = self.options.save_best and (self.best is None or loss < self.best["loss"])
        if improved:
            self.best = {"step": step, "loss": loss, "metric": "validation_loss"}
        if accelerator.is_main_process:
            logging.info("step %d: eval %s", step,
                         format_task_losses(self.eval_task_losses, self.options.task_id_descriptions or {}))
            logging.info('Validation timing: data=%.3fs/batch, compute=%.3fs/batch, total=%.1fs, %.1f samples/s',
                         self.eval_timing_metrics['eval_dataloading_s'], self.eval_timing_metrics['eval_compute_s'],
                         self.eval_timing_metrics['eval_duration_s'], self.eval_timing_metrics['eval_samples_per_s'])
            self.record("validation", step, {"loss": loss, "best": improved, **self.eval_task_losses,
                        **self.eval_timing_metrics})
        return loss, improved

    def checkpoint_saved(self, checkpoint, improved):
        run = checkpoint / "run"
        write_json(run / "data.json", self.data_record)
        write_json(run / "split.json", self.split)
        write_json(run / "resolved_config.json", read_json(next(p for p in (self.output / "metadata/resolved_config.json", self.output / "resolved_config.json") if p.exists())))
        write_json(self.output / "metadata/normalization_stats.json", self.stats)
        write_json(run / "normalization_stats.json", self.stats)
        if self.best:
            self.best = resolve_best_reference(self.output, self.best)
            write_json(run / "best.json", self.best)
            write_best_reference(self.output, self.best)
        if improved:
            logging.info("Best validation loss %.6f at step %d: %s",
                         self.best["loss"], self.best["step"], self.best["checkpoint"])

    def update_last(self, checkpoint):
        step = read_json(checkpoint / "training_state/training_step.json")["step"]
        write_latest(self.output, checkpoint, step)
        prune_checkpoints(self.output, self.options.keep_last_checkpoints)

    def finish(self):
        if hasattr(self, "file_handler"):
            logging.getLogger().removeHandler(self.file_handler)
            self.file_handler.close()


@contextmanager
def preserve_rng(seed):
    import torch
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def run_training(config_path, *, resume_timestamp=None, check_only=False, list_tasks=False, prepare_data=False):
    runtime = None
    try:
        cfg, collection = load_config(Path(config_path), resume_timestamp=resume_timestamp)
        if prepare_data:
            from src.data.manager import DatasetManager, load_links
            catalog = project_path(collection.catalog_path)
            DatasetManager(catalog.parent).add(load_links(project_path(collection.links_file)),
                                               repo_id=cfg.dataset.repo_id, replace=True)
        if not project_path(collection.catalog_path).exists():
            raise FileNotFoundError("Dataset catalog missing. Run main.py smolvla-train --prepare-data first.")
        if check_only:
            from src.data.manager import load_links, parse_repo
            expected_sources = {parse_repo(url) for url in load_links(project_path(collection.links_file))}
            current_sources = set(read_json(project_path(collection.catalog_path))['sources'])
            if expected_sources != current_sources:
                raise ValueError('Dataset links and merged catalog differ. Run main.py smolvla-train --prepare-data to update the merge.')
        runtime = TrainingRun(cfg, collection)
        if list_tasks:
            print(json.dumps(runtime.task_listing(), ensure_ascii=False, indent=2))
            return 0
        if check_only:
            runtime.validate(cfg)
            print(json.dumps({"mode": "smolvla-train", "dataset": runtime.data_record,
                "tasks": runtime.task_listing(), "train_episodes": len(runtime.split["train"]),
                "validation_episodes": len(runtime.split["validation"]), "steps": cfg.steps,
                "output_dir": str(cfg.output_dir)}, ensure_ascii=False, indent=2))
            return 0
        from src.smolvla.train_loop import train
        train(cfg, runtime)
        if runtime.is_main_process:
            write_json(runtime.output / 'run.json', dict(mode='smolvla-train', status='completed',
                       timestamp=runtime.run_timestamp, timezone='Asia/Seoul', step=cfg.steps))
        return 0
    finally:
        if runtime:
            runtime.finish()
