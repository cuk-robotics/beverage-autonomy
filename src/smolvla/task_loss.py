"""Observe official SmolVLA losses without changing the training objective."""

from contextlib import contextmanager

import torch


class TaskLossTracker:
    def __init__(self, task_ids, device):
        self.task_ids = tuple(sorted(task_ids))
        # Squared-error sums and valid action-element counts, in a fixed rank-independent order.
        self.totals = torch.zeros((len(self.task_ids), 2), dtype=torch.float64, device=device)

    @contextmanager
    def capture(self, policy, batch, task_indices, accelerator):
        """Capture unreduced errors from the same forward used for training/evaluation."""
        action_dim = batch["action"].shape[-1]
        task_indices = task_indices.detach().reshape(-1).to(self.totals.device)
        unwrapped = accelerator.unwrap_model(policy)

        def observe(output):
            with torch.no_grad():
                errors = output.detach()[..., :action_dim]
                mask = batch.get("action_is_pad")
                valid = torch.ones(errors.shape[:2], dtype=torch.bool, device=errors.device)
                if mask is not None:
                    valid = ~mask.to(device=errors.device, dtype=torch.bool)
                sums = (errors * valid.unsqueeze(-1)).sum(dim=(1, 2), dtype=torch.float64)
                counts = valid.sum(dim=1).to(torch.float64) * errors.shape[-1]
                for row, task_id in enumerate(self.task_ids):
                    selected = task_indices == task_id
                    self.totals[row, 0] += sums[selected].sum()
                    self.totals[row, 1] += counts[selected].sum()

        # SmolVLA calls self.model.forward(...) directly, bypassing nn.Module hooks.
        model = unwrapped.model
        original_forward = model.forward
        had_override = "forward" in model.__dict__

        def forward_with_metrics(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            observe(output)
            return output

        model.forward = forward_with_metrics
        try:
            yield
        finally:
            if had_override:
                model.forward = original_forward
            else:
                del model.forward

    def compute(self, accelerator):
        totals = accelerator.reduce(self.totals.clone(), reduction="sum").cpu().tolist()
        return {f"loss_task_{task_id}": total / count
                for task_id, (total, count) in zip(self.task_ids, totals) if count > 0}

    def reset(self):
        self.totals.zero_()


def format_task_losses(metrics, descriptions):
    return " ".join(f"{key}({descriptions.get(key.removeprefix('loss_task_'), key.removeprefix('loss_task_'))}):{value:.5f}"
                    for key, value in metrics.items())
