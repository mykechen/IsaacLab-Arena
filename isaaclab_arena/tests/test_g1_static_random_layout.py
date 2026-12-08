# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the randomized apple + plate layout (``--layout_area``) of ``galileo_g1_static_pick_and_place``.

The sampler and config checks run without Isaac Sim; one test builds the real scene and checks the poses
written by the reset event over several resets.
"""

import torch
import traceback

import pytest

from isaaclab_arena.tests.utils.subprocess import run_simulation_app_function

# Arena modules are imported inside the tests: importing them here loads pxr before SimulationApp starts, which
# crashes the simulator test at startup (heap corruption in libusd_tf).
AREA_NAMES = ("full", "stage1")

NUM_ENVS = 1  # the default g1_wbc_agile_pink embodiment (PINK IK) supports a single env only
NUM_RESETS = 12
TOL_M = 1e-4


def _check_layouts(apple_xy: torch.Tensor, plate_xy: torch.Tensor, area, min_gap_m: float, tol: float = 0.0):
    for xy, xr, yr in ((apple_xy, area.apple_x, area.apple_y), (plate_xy, area.plate_x, area.plate_y)):
        assert (xy[:, 0] >= xr[0] - tol).all() and (xy[:, 0] <= xr[1] + tol).all(), f"X outside {xr}: {xy[:, 0]}"
        assert (xy[:, 1] >= yr[0] - tol).all() and (xy[:, 1] <= yr[1] + tol).all(), f"Y outside {yr}: {xy[:, 1]}"
    assert (apple_xy[:, 1] > plate_xy[:, 1] - tol).all(), "apple must be left of the plate (apple Y > plate Y)"
    gap = torch.linalg.norm(apple_xy - plate_xy, dim=1)
    assert (gap >= min_gap_m - tol).all(), f"apple-plate gap below {min_gap_m}: {gap.min()}"


# The simulator test comes first so SimulationApp starts before the other tests import Arena (pxr) modules.
def _test_reset_writes_random_left_only_layouts(simulation_app) -> bool:
    import warp as wp

    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena_environments.galileo_g1_static_pick_and_place_environment import (
        GalileoG1StaticPickAndPlaceEnvironment,
        GalileoG1StaticPickAndPlaceEnvironmentCfg,
    )
    from isaaclab_arena_environments.mdp.galileo_g1_static_pick_and_place.layout import LAYOUT_AREAS, LAYOUT_MIN_GAP_M

    env = None
    try:
        cfg = GalileoG1StaticPickAndPlaceEnvironmentCfg(layout_area="stage1")
        arena_env = GalileoG1StaticPickAndPlaceEnvironment().build(cfg)
        args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", str(NUM_ENVS)])
        env = ArenaEnvBuilder(arena_env, arena_env_builder_cfg_from_argparse(args_cli)).make_registered()
        scene = env.unwrapped.scene
        origins = scene.env_origins[:, :2]
        apple_name, plate_name = cfg.object, cfg.destination
        seen = []
        for _ in range(NUM_RESETS):
            env.reset()
            apple_xy = wp.to_torch(scene[apple_name].data.root_pos_w)[:, :2].to(origins.device) - origins
            plate_xy = wp.to_torch(scene[plate_name].data.root_pos_w)[:, :2].to(origins.device) - origins
            _check_layouts(apple_xy.cpu(), plate_xy.cpu(), LAYOUT_AREAS["stage1"], LAYOUT_MIN_GAP_M, tol=TOL_M)
            seen.append(torch.cat([apple_xy, plate_xy], 1).cpu())
        seen = torch.cat(seen)
        # NUM_ENVS x NUM_RESETS draws: the layout must actually vary (not the fixed default poses).
        assert seen.std(0).min() > 0.01, f"layouts barely vary: per-coordinate std {seen.std(0)}"
        print(f"Success: {seen.shape[0]} layouts, per-coordinate std {seen.std(0).tolist()}")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return False
    finally:
        if env is not None:
            env.close()
    return True


def test_reset_writes_random_left_only_layouts():
    result = run_simulation_app_function(_test_reset_writes_random_left_only_layouts, headless=True)
    assert result, f"Test {_test_reset_writes_random_left_only_layouts.__name__} failed"


@pytest.mark.parametrize("area_name", AREA_NAMES)
def test_sampler_respects_area_and_rule(area_name):
    from isaaclab_arena_environments.mdp.galileo_g1_static_pick_and_place.layout import (
        LAYOUT_AREAS,
        LAYOUT_MIN_GAP_M,
        sample_left_only_layout,
    )

    area = LAYOUT_AREAS[area_name]
    gen = torch.Generator().manual_seed(0)
    apple, plate = sample_left_only_layout(20000, area, generator=gen)
    _check_layouts(apple, plate, area, LAYOUT_MIN_GAP_M)
    # The rule only rejects a minority of draws, so each box should still be covered close to its edges.
    for xy, xr, yr in ((apple, area.apple_x, area.apple_y), (plate, area.plate_x, area.plate_y)):
        assert xy[:, 0].min() < xr[0] + 0.01 and xy[:, 0].max() > xr[1] - 0.01
        assert xy[:, 1].min() < yr[0] + 0.01 and xy[:, 1].max() > yr[1] - 0.01


def test_sampler_is_seeded():
    from isaaclab_arena_environments.mdp.galileo_g1_static_pick_and_place.layout import (
        LAYOUT_AREAS,
        sample_left_only_layout,
    )

    a1, p1 = sample_left_only_layout(50, LAYOUT_AREAS["full"], generator=torch.Generator().manual_seed(3))
    a2, p2 = sample_left_only_layout(50, LAYOUT_AREAS["full"], generator=torch.Generator().manual_seed(3))
    assert torch.equal(a1, a2) and torch.equal(p1, p2)


def test_sampler_raises_when_rule_is_impossible():
    from isaaclab_arena_environments.mdp.galileo_g1_static_pick_and_place.layout import (
        LayoutArea,
        sample_left_only_layout,
    )

    # Apple box entirely to the right of the plate box: no draw can satisfy apple Y > plate Y.
    area = LayoutArea(apple_x=(0.6, 0.7), apple_y=(-0.2, -0.1), plate_x=(0.6, 0.7), plate_y=(0.0, 0.1))
    with pytest.raises(RuntimeError, match="still rejected"):
        sample_left_only_layout(5, area, max_rounds=20)


def test_cfg_validation():
    from isaaclab_arena_environments.galileo_g1_static_pick_and_place_environment import (
        GalileoG1StaticPickAndPlaceEnvironmentCfg,
    )

    assert GalileoG1StaticPickAndPlaceEnvironmentCfg(layout_area="stage1").layout_area == "stage1"
    with pytest.raises(AssertionError, match="layout_area must be one of"):
        GalileoG1StaticPickAndPlaceEnvironmentCfg(layout_area="huge")
    with pytest.raises(AssertionError, match="replaces apple_xy_range_m"):
        GalileoG1StaticPickAndPlaceEnvironmentCfg(layout_area="full", plate_offset_x_m=0.05)
    with pytest.raises(AssertionError, match="only applies with layout_area"):
        GalileoG1StaticPickAndPlaceEnvironmentCfg(layout_min_gap_m=0.15)
