from random import randint
from typing import List, Optional, Tuple, Union

import torch


def _masked_gather(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    if len(idx) != len(points):
        raise ValueError("points and idx must have the same batch dimension")

    _, _, dim = points.shape
    if idx.ndim == 2:
        idx_expanded = idx[..., None].expand(-1, -1, dim)
    elif idx.ndim == 3:
        k = idx.shape[2]
        idx_expanded = idx[..., None].expand(-1, -1, -1, dim)
        points = points[:, :, None, :].expand(-1, -1, k, -1)
    else:
        raise ValueError(f"idx format is not supported {idx.shape!r}")

    padding = idx_expanded.eq(-1)
    idx_expanded = idx_expanded.clone()
    idx_expanded[padding] = 0
    gathered = points.gather(dim=1, index=idx_expanded)
    gathered[padding] = 0.0
    return gathered


def sample_farthest_points(
    points: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    K: Union[int, List[int], torch.Tensor] = 50,
    random_start_point: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if points.ndim != 3:
        raise ValueError(f"points must have shape (N, P, D), got {points.shape!r}")

    batch_size, num_points, _ = points.shape
    device = points.device

    if lengths is None:
        lengths = torch.full((batch_size,), num_points, dtype=torch.int64, device=device)
    else:
        lengths = lengths.to(device=device, dtype=torch.int64)
        if lengths.shape != (batch_size,):
            raise ValueError("points and lengths must have same batch dimension.")
        if torch.any(lengths > num_points):
            raise ValueError("A value in lengths was too large.")
        if torch.any(lengths < 0):
            raise ValueError("A value in lengths was negative.")

    if isinstance(K, int):
        k_tensor = torch.full((batch_size,), K, dtype=torch.int64, device=device)
    elif isinstance(K, list):
        k_tensor = torch.tensor(K, dtype=torch.int64, device=device)
    else:
        k_tensor = K.to(device=device, dtype=torch.int64)

    if k_tensor.shape != (batch_size,):
        raise ValueError("K and points must have the same batch dimension")
    if torch.any(k_tensor < 0):
        raise ValueError("K must be non-negative")

    max_k = int(k_tensor.max().item()) if batch_size > 0 else 0
    sampled_indices = torch.full(
        (batch_size, max_k),
        fill_value=-1,
        dtype=torch.int64,
        device=device,
    )

    work_points = points.to(torch.float32)
    with torch.no_grad():
        for batch_idx in range(batch_size):
            valid_count = int(lengths[batch_idx].item())
            sample_count = min(valid_count, int(k_tensor[batch_idx].item()))
            if sample_count == 0:
                continue

            selected_idx = randint(0, valid_count - 1) if random_start_point else 0
            sampled_indices[batch_idx, 0] = selected_idx
            closest_dists = work_points.new_full((valid_count,), float("inf"))

            for sample_idx in range(1, sample_count):
                diff = work_points[batch_idx, selected_idx] - work_points[batch_idx, :valid_count]
                dist_to_last = (diff * diff).sum(dim=-1)
                closest_dists = torch.min(closest_dists, dist_to_last)
                selected_idx = int(torch.argmax(closest_dists).item())
                sampled_indices[batch_idx, sample_idx] = selected_idx

    return _masked_gather(work_points, sampled_indices), sampled_indices
