# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Randomized apple + plate layout for ``galileo_g1_static_pick_and_place``.

Each reset draws the apple and the plate independently and uniformly from their own XY box
(env-local frame, positions of the assets' spawn origins), and redraws until the layout is
"left-only": the apple is on the robot's left of the plate (apple Y > plate Y) and the two
are at least ``min_gap_m`` apart centre to centre.

The areas come from a head-camera visibility map and a Mimic left-arm reach test: every
point is fully visible from the head camera at the start pose, and Mimic generated
on-plate demos at the far corners (about 26-37% yield vs 56% at the default layout).
Layouts with the apple to the right of the plate are excluded because Mimic, built from
left-to-right source demos, almost never placed the apple there (1/37).
"""

from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass(frozen=True)
class LayoutArea:
    """Uniform XY boxes for the apple and plate spawn origins, env-local metres."""

    apple_x: tuple[float, float]
    apple_y: tuple[float, float]
    plate_x: tuple[float, float]
    plate_y: tuple[float, float]


LAYOUT_AREAS: dict[str, LayoutArea] = {
    # About half of the full area, around the tuned default layout.
    "stage1": LayoutArea(apple_x=(0.58, 0.73), apple_y=(0.14, 0.29), plate_x=(0.60, 0.73), plate_y=(-0.06, 0.12)),
    "full": LayoutArea(apple_x=(0.55, 0.77), apple_y=(0.10, 0.32), plate_x=(0.58, 0.76), plate_y=(-0.12, 0.14)),
}

# Apple radius ~3.05 cm + plate radius 7.5 cm = 10.6 cm when touching; 12.5 cm leaves ~2 cm.
LAYOUT_MIN_GAP_M = 0.125


def _uniform(n: int, bounds: tuple[float, float], device, generator) -> torch.Tensor:
    lo, hi = bounds
    return lo + (hi - lo) * torch.rand(n, device=device, generator=generator)


def sample_left_only_layout(
    num: int,
    area: LayoutArea,
    min_gap_m: float = LAYOUT_MIN_GAP_M,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
    max_rounds: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``num`` left-only layouts. Returns (apple_xy, plate_xy), each of shape (num, 2).

    Rejection sampling: about 84% of draws pass for the shipped areas, so a few rounds suffice.
    """
    apple = torch.empty(num, 2, device=device)
    plate = torch.empty(num, 2, device=device)
    todo = torch.arange(num, device=device)
    for _ in range(max_rounds):
        if todo.numel() == 0:
            return apple, plate
        n = todo.numel()
        a = torch.stack([_uniform(n, area.apple_x, device, generator), _uniform(n, area.apple_y, device, generator)], 1)
        p = torch.stack([_uniform(n, area.plate_x, device, generator), _uniform(n, area.plate_y, device, generator)], 1)
        ok = (a[:, 1] > p[:, 1]) & (torch.linalg.norm(a - p, dim=1) >= min_gap_m)
        apple[todo[ok]] = a[ok]
        plate[todo[ok]] = p[ok]
        todo = todo[~ok]
    raise RuntimeError(
        f"sample_left_only_layout: {todo.numel()} layouts still rejected after {max_rounds} rounds; "
        f"area {area} cannot satisfy apple Y > plate Y with a {min_gap_m} m gap."
    )


def randomize_left_only_layout(
    env,
    env_ids: torch.Tensor | None,
    apple_name: str,
    plate_name: str,
    area_name: str,
    min_gap_m: float,
    apple_z: float,
    plate_z: float,
) -> None:
    """Reset event: place apple and plate at a fresh left-only layout in each reset env.

    Uses torch's global RNG, which Isaac Lab seeds from the env seed, so runs are reproducible.
    Orientation is the identity (xyzw) and velocities are zeroed, as the fixed-pose reset does.
    The area is passed by name: Isaac Lab rewrites event params, which a frozen dataclass does not allow.
    """
    area = LAYOUT_AREAS[area_name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if env_ids.numel() == 0:
        return
    env_ids = env_ids.to(env.device)
    apple_xy, plate_xy = sample_left_only_layout(env_ids.numel(), area, min_gap_m, device=env.device)
    origins = env.scene.env_origins[env_ids, 0:3]
    identity_xyzw = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device).expand(env_ids.numel(), 4)
    for name, xy, z in ((apple_name, apple_xy, apple_z), (plate_name, plate_xy, plate_z)):
        pos = torch.cat([xy, torch.full((env_ids.numel(), 1), z, device=env.device)], dim=1) + origins
        asset = env.scene[name]
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, identity_xyzw], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(env_ids.numel(), 6, device=env.device), env_ids=env_ids
        )
