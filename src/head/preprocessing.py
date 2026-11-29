"""Transfer compact evaluation RGB batches and normalize without CPU float copies."""
import torch


@torch.no_grad()
def prepare_image_batch(batch, device):
    batch = dict(batch)
    for key, value in batch.items():
        if not key.startswith('observation.images.') or not isinstance(value, torch.Tensor) or value.ndim < 3:
            continue
        value = value.to(device, non_blocking=True)
        if value.dtype == torch.uint8:
            # A GPU tensor denominator avoids CUDA's scalar-reciprocal shortcut,
            # matching the original CPU float32 / 255 bit for bit for all RGB values.
            denominator = torch.tensor(255., device=value.device) if value.is_cuda else 255.
            value = value.float().div_(denominator)
        batch[key] = value
    return batch
