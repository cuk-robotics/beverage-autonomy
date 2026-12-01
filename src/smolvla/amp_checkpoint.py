"""Persist Accelerate's GradScaler alongside LeRobot's official training state."""

import logging
from pathlib import Path

from src.common.io import read_json, write_json

SCALER_STATE_FILE = "grad_scaler_state.json"


def _active_scaler(accelerator):
    scaler = getattr(accelerator, "scaler", None)
    return scaler if scaler is not None and scaler.is_enabled() else None


def save_grad_scaler(checkpoint_dir: Path, accelerator) -> None:
    # Called after optimizer.step()/scaler.update(), at a completed step boundary.
    scaler = _active_scaler(accelerator)
    write_json(Path(checkpoint_dir) / "training_state" / SCALER_STATE_FILE, {
        "mixed_precision": accelerator.mixed_precision,
        "state": scaler.state_dict() if scaler is not None else None,
    })


def load_grad_scaler(checkpoint_dir: Path, accelerator) -> bool:
    path = Path(checkpoint_dir) / "training_state" / SCALER_STATE_FILE
    scaler = _active_scaler(accelerator)
    if not path.is_file():
        if scaler is not None:
            logging.warning("기존 체크포인트에 GradScaler 상태가 없어 초기값으로 재개합니다: %s", path)
        return False
    saved = read_json(path)
    state = saved["state"]
    if scaler is None:
        if state is not None:
            logging.warning("현재 정밀도 모드(%s)에는 GradScaler가 없어 저장된 scaler 상태를 사용하지 않습니다.",
                            accelerator.mixed_precision)
        return False
    if state is None:
        logging.warning("체크포인트에 활성 GradScaler 상태가 없어 초기값으로 재개합니다: %s", path)
        return False
    scaler.load_state_dict(state)
    logging.info("GradScaler 상태 복원: scale=%s, growth_tracker=%s",
                 state["scale"], state["_growth_tracker"])
    return True
