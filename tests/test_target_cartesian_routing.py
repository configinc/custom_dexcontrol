"""Exercise actual dispatch and frame methods without opening hardware."""
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

_stub = ModuleType("base_arm_teleop")
_stub.BaseIKController = object
sys.modules.setdefault("base_arm_teleop", _stub)

from dexcontrol.core.vega.robot import VegaRobot
from dexcontrol.core.robotenv_vega.server import VegaRobotEnvService


@pytest.mark.parametrize("interpolated", [False, True])
@pytest.mark.parametrize("space", ["target_cartesian", "cartesian_delta"])
def test_actual_dispatch(interpolated, space):
    robot = VegaRobot.__new__(VegaRobot)
    robot.control_hz = 20
    robot.get_robot_state = lambda: ({"joint_positions": np.zeros(7)}, {})
    robot._split_arm_hand_action = lambda a, dof, s: (a[:dof], a[dof:])
    calls = []
    robot._solve_cartesian_target = lambda a: calls.append(("absolute", a.copy())) or np.zeros(7)
    robot._solve_cartesian_delta = lambda p, r: calls.append(("delta", np.r_[p, r])) or np.zeros(7)
    robot._ema_alpha = 0
    robot.update_joints = lambda *a, **k: None
    robot._apply_hand_action = lambda *a, **k: None
    robot._interp_lock = threading.Lock()
    robot._interpolator = SimpleNamespace(add_point=lambda *a: None) if interpolated else None
    action = np.array([.56, .4, 1.04, 3.11, .047, 1.72, .5])
    if interpolated:
        robot.add_command_point(action, space)
    else:
        robot.update_command(action, space)
    assert len(calls) == 1
    assert calls[0][0] == ("absolute" if space == "target_cartesian" else "delta")
    np.testing.assert_array_equal(calls[0][1], action[:6])


def test_absolute_target_uses_same_seed_for_fk_and_ik():
    robot = VegaRobot.__new__(VegaRobot)
    seed = np.arange(7, dtype=float)
    robot._ik_seed_joints = lambda: seed
    robot._max_linear_delta = .01
    robot._max_rotation_delta = .1
    seen = []
    robot._get_cartesian_pose = lambda joint_positions: seen.append(joint_positions) or np.zeros(6)
    robot._solve_cartesian_delta = lambda p, r, seed: (p, r, seed)
    p, r, actual_seed = robot._solve_cartesian_target(np.array([1., 0, 0, 0, 0, 1.]))
    assert seen[0] is seed and actual_seed is seed
    assert np.linalg.norm(p) == pytest.approx(.01)
    assert R.from_euler("xyz", r).magnitude() == pytest.approx(.1)


def test_absolute_frame_conversion_roundtrip():
    service = VegaRobotEnvService.__new__(VegaRobotEnvService)
    service.R_robot_to_world = R.from_euler("xyz", [.2, -.4, .8]).as_matrix()
    service.R_world_to_robot = service.R_robot_to_world.T
    pose = np.array([.5, .4, 1., 2.8, .3, -1., .7])
    actual = service._transform_target_to_robot_frame(service._transform_state_to_env_frame(pose))
    np.testing.assert_allclose(actual[:3], pose[:3], atol=1e-12)
    assert (R.from_euler("xyz", actual[3:6]) * R.from_euler("xyz", pose[3:6]).inv()).magnitude() < 1e-12
    assert actual[6] == pose[6]
