# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import yaml
from dataclasses import dataclass
from typing import Any

from openpi_client import image_tools

from isaaclab_arena_openpi.policy.pi0_remote_policy import Pi0EmbodimentAdapter

DATASET_GROUPS = ("left_leg", "right_leg", "waist", "left_arm", "left_hand", "right_arm", "right_hand")
"""Joint groups in LeRobot dataset order (observation.state / action of the G1 static apple data)."""

UPPER_BODY_GROUPS = ("waist", "left_arm", "left_hand", "right_arm", "right_hand")
"""Groups the policy predicts (dataset slice 12:43); the WBC owns the legs."""

BASE_HEIGHT_CMD = 0.72
"""Base height command; constant in all training demos (median 0.72)."""

NUM_NAVIGATE_CMD = 3
NUM_BASE_HEIGHT_CMD = 1
NUM_TORSO_ORIENTATION_RPY_CMD = 3


@dataclass(frozen=True)
class G1Observation:
    """Per-env tensors needed to assemble an openpi G1 request."""

    head_image: np.ndarray
    """(H, W, 3) uint8 head camera image."""

    joint_position: np.ndarray
    """(43,) joint positions in dataset order."""


class Pi0G1Adapter(Pi0EmbodimentAdapter):
    """Wire format for the pi0.5 G1 static apple fine-tune (openpi config pi05_g1_apple_lora).

    Sends the head camera and the 43-D joint state in dataset order; maps the 31-D upper-body action back to
    the 50-D G1 WBC action (legs zero, navigate zero, base height constant), as the GR00T and OpenWAM clients do.
    """

    action_dim = 31

    open_loop_horizon_by_variant = {"pi05": 40}
    """Replay the whole 40-step chunk (0.8 s), matching GR00T M-wide's action_chunk_length."""

    target_image_size = (224, 224)
    arena_head_camera_key = "robot_head_cam_rgb"
    arena_camera_obs_group = "camera_obs"
    arena_policy_obs_group = "policy"
    policy_joints_config_path = "isaaclab_arena_gr00t/embodiments/g1/gr00t_43dof_joint_space.yaml"
    sim_joints_config_path = "isaaclab_arena_gr00t/embodiments/g1/43dof_joint_space.yaml"

    def __init__(self) -> None:
        with open(self.policy_joints_config_path) as f:
            policy_groups = yaml.safe_load(f)["joints"]
        with open(self.sim_joints_config_path) as f:
            self.sim_joints: dict[str, int] = yaml.safe_load(f)["joints"]
        dataset_names = [name for group in DATASET_GROUPS for name in policy_groups[group]]
        upper_names = [name for group in UPPER_BODY_GROUPS for name in policy_groups[group]]
        assert len(dataset_names) == len(self.sim_joints) == 43
        assert len(upper_names) == self.action_dim
        self.dataset_index = np.asarray([self.sim_joints[n] for n in dataset_names], dtype=np.int64)
        self.upper_index = np.asarray([self.sim_joints[n] for n in upper_names], dtype=np.int64)
        self.sim_action_dim = (
            len(self.sim_joints) + NUM_NAVIGATE_CMD + NUM_BASE_HEIGHT_CMD + NUM_TORSO_ORIENTATION_RPY_CMD
        )

    def extract(self, observation: dict[str, Any], env_id: int) -> G1Observation:
        image = observation[self.arena_camera_obs_group][self.arena_head_camera_key][env_id].detach().cpu().numpy()
        joint_pos = observation[self.arena_policy_obs_group]["robot_joint_pos"][env_id].detach().cpu().numpy()
        return G1Observation(
            head_image=np.ascontiguousarray(image[..., :3]),
            joint_position=joint_pos.astype(np.float32)[self.dataset_index],
        )

    def pack_request(self, extracted: G1Observation, language_instruction: str) -> dict[str, Any]:
        target_height, target_width = self.target_image_size
        return {
            "observation/image": image_tools.resize_with_pad(extracted.head_image, target_height, target_width),
            "observation/state": extracted.joint_position,
            "prompt": language_instruction,
        }

    def to_sim_actions(self, chunk: np.ndarray) -> np.ndarray:
        """Map an (H, 31) upper-body chunk to the (H, 50) G1 WBC action."""
        sim = np.zeros((chunk.shape[0], self.sim_action_dim), dtype=np.float32)
        sim[:, self.upper_index] = chunk
        n = len(self.sim_joints)
        sim[:, n + NUM_NAVIGATE_CMD : n + NUM_NAVIGATE_CMD + NUM_BASE_HEIGHT_CMD] = BASE_HEIGHT_CMD
        return sim
