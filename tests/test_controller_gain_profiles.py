"""Actual Vega handlers + loopback gRPC; only SDK/hardware is replaced."""
from concurrent import futures
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import MethodType, ModuleType, SimpleNamespace

import grpc
import numpy as np
import pytest

stub = ModuleType("base_arm_teleop")
stub.BaseIKController = object
sys.modules.setdefault("base_arm_teleop", stub)

from dexcontrol.core.robotenv_vega.server import VegaRobotEnvService
from core.robotenv_vega.controller_gain_profiles import ControllerGainProfiles, GainProfileBusy, add_rpc
from proto import robotenv_pb2 as pb, robotenv_pb2_grpc as rpc


class Arm:
    def __init__(self):
        self.p = [1.] * 7
        self.calls = []
        self.failure = None
        self.read_failure = False
        self.mismatch = False
        self.entered = threading.Event()
        self.release = None
        self.operation = 2  # ENABLED
        self.drop_joint_writes = 0  # next N writes leave joint 5 unchanged
        self.enable_works = True
        self.ignore_enables = 0
        self.mode_calls = 0

    def get_joint_pos(self):
        return np.zeros(7)

    def set_modes(self, modes):
        assert modes == ["position"] * 7
        self.mode_calls += 1
        if self.ignore_enables:
            self.ignore_enables -= 1
        elif self.enable_works:
            self.operation = 2

    def get_pid(self):
        if self.read_failure:
            raise RuntimeError("read timeout")
        return dict(success=True, p=deepcopy(self.p))

    def set_pid(self, p):
        self.calls.append(list(p))
        self.entered.set()
        if self.release is not None:
            assert self.release.wait(3)
        self.operation = 1  # firmware factory-mode save leaves the arm DISABLED
        if self.failure:
            return dict(success=False, message=self.failure)
        if not self.mismatch:
            old = self.p
            self.p = list(p)
            if self.drop_joint_writes:
                self.drop_joint_writes -= 1
                self.p[5] = old[5]
        return dict(success=True, p=deepcopy(self.p))


def rig():
    service = VegaRobotEnvService.__new__(VegaRobotEnvService)
    arm = Arm()
    service._robot = SimpleNamespace(arm=arm, hand=None, interpolation_enabled=False,
        get_robot_state=lambda: ({"joint_velocities": np.zeros(7), "cartesian_position": np.zeros(7)}, {}),
        update_command=lambda *a, **kw: None,
        create_action_dict=lambda *a, **kw: {"target_cartesian_delta": [0.] * 6},
        reset_filter_state=lambda: None,
        sync_motion_manager_with_arm=lambda pose: None,
        robot=SimpleNamespace(get_component_status=lambda show=False: {"states": {
            "left_arm": {"connection": 2, "operation": arm.operation},
            "right_arm": {"connection": 2, "operation": arm.operation}}}))
    sys.modules[ControllerGainProfiles.__module__].EVENT_LOG_PATH = os.devnull
    sys.modules[ControllerGainProfiles.__module__].ARM_ENABLE_HOLD_S = 0
    service._cmd_lock = threading.Lock()
    service._force_calibration_admission_lock = threading.Lock()
    service._force_calibration_owns_robot = threading.Event()
    service._cancel_move = threading.Event()
    service._control_loop_thread = None
    service._control_loop_hz = 0
    service._controller_gain_profiles = ControllerGainProfiles(service)
    service._create_observation = lambda: ({}, 123)
    service._safe_observation = service._create_observation
    service._execute_reset_sequence = lambda *a, **kw: None
    service._start_control_loop = lambda: None
    service._stop_control_loop = lambda: None
    service.reset_joints = np.zeros(7)
    service.arm_side = "left"
    service.robot_model = "vega_1"
    service.gripper_type = "robotiq"
    service.frame_type = "vega_mobile_base"
    service.control_hz = 20
    service._max_lin_delta = .06
    service._max_rot_delta = .2
    service.R_world_to_robot = None
    return service, service._controller_gain_profiles


def context():
    return SimpleNamespace(code=None, set_code=lambda _: None, set_details=lambda _: None)


def reset(service):
    assert service.Reset(pb.ResetRequest(mode="home"), context()).status == "SUCCESS"


@pytest.mark.parametrize("profile,scale", [("soft", .5), ("base", 1.), ("hard", 2.)])
def test_actual_reset_set_readback_and_step_recording(profile, scale):
    service, gain = rig()
    assert not gain.get()["applied"]
    assert not service._robot.arm.calls
    reset(service)
    state = gain.set({"profile": profile})
    assert state["applied"] and state["factory_p_multipliers"] == [scale] * 7
    assert gain.get() == state
    assert service._robot.arm.calls == ([] if scale == 1 else [[scale] * 7])
    service._robot.arm.read_failure = True  # No slow PID reads on Step.
    response = service.Step(pb.StepRequest(action_space="cartesian_delta", action=[0.] * 7), context())
    assert response.status == "SUCCESS"
    assert response.action_info["controller_gain_profile"].string_value == profile
    assert list(response.action_info["controller_factory_p_multipliers"].float_array.values) == [scale] * 7
    assert not gain.reset_ready


def test_no_compounding_and_stable_config():
    service, gain = rig()
    before = service.GetConfig(None, None).metadata["controller_gain_profile_json"]
    reset(service)
    for name in ["hard", "soft", "base", "hard", "hard"]:
        gain.set({"profile": name})
    assert service._robot.arm.calls == [[2.] * 7, [.5] * 7, [1.] * 7, [2.] * 7]
    assert service.GetConfig(None, None).metadata["controller_gain_profile_json"] == before
    assert gain.get()["d_policy"] == "unchanged"


def test_current_reset_and_step_do_not_qualify_set():
    service, gain = rig()
    service.Reset(pb.ResetRequest(mode="current"), context())
    with pytest.raises(GainProfileBusy, match="physical Reset"):
        gain.set({"profile": "hard"})
    reset(service)
    gain.before_step()
    with pytest.raises(GainProfileBusy, match="physical Reset"):
        gain.set({"profile": "hard"})


@pytest.mark.parametrize("velocity", [[.011] * 7, [float("nan")] * 7, [0.] * 6])
def test_stationary_gate(velocity):
    service, gain = rig()
    reset(service)
    service._robot.get_robot_state = lambda: ({"joint_velocities": velocity}, {})
    with pytest.raises(GainProfileBusy, match="stationary"):
        gain.set({"profile": "hard"})
    assert not service._robot.arm.calls


@pytest.mark.parametrize("payload", [{}, {"profile": "other"}, {"profile": "soft", "d": 1}, []])
def test_invalid_requests(payload):
    service, gain = rig()
    with pytest.raises(ValueError):
        gain.set(payload)
    assert not service._robot.arm.calls


@pytest.mark.parametrize("blocker", ["command", "calibration", "admission", "shutdown"])
def test_ownership(blocker):
    service, gain = rig()
    reset(service)
    lock = None
    if blocker == "command":
        lock = service._cmd_lock
    elif blocker == "admission":
        lock = service._force_calibration_admission_lock
    elif blocker == "calibration":
        service._force_calibration_owns_robot.set()
    else:
        gain.shutdown()
    if lock:
        lock.acquire()
    try:
        with pytest.raises(GainProfileBusy):
            gain.set({"profile": "hard"})
    finally:
        if lock:
            lock.release()
    assert not service._robot.arm.calls


@pytest.mark.parametrize("failure", ["timeout", "mismatch"])
def test_failed_apply_blocks_step_and_recovers(failure):
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    arm.failure = "timeout" if failure == "timeout" else None
    arm.mismatch = failure == "mismatch"
    arm.read_failure = failure == "read"
    with pytest.raises(RuntimeError):
        gain.set({"profile": "hard"})
    assert not gain.get()["applied"]
    with pytest.raises(GainProfileBusy):
        gain.before_step()
    arm.failure = None
    arm.mismatch = arm.read_failure = False
    reset(service)
    assert gain.set({"profile": "hard"})["applied"]


def test_reset_does_not_verify_stale_readback():
    service, gain = rig()
    reset(service)
    gain.set({"profile": "hard"})
    service._robot.arm.read_failure = True
    reset(service)
    assert not gain.get()["applied"]
    with pytest.raises(GainProfileBusy):
        gain.before_step()


def test_worker_stop_must_finish_before_firmware_write():
    service, gain = rig()
    reset(service)
    thread = SimpleNamespace(is_alive=lambda: True)
    service._control_loop_thread = thread
    with pytest.raises(GainProfileBusy, match="worker"):
        gain.set({"profile": "hard"})
    assert service._control_loop_thread is thread
    assert not service._robot.arm.calls


def test_delay_blocks_step_reset_and_reports_applying():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    arm.release = threading.Event()
    with futures.ThreadPoolExecutor() as pool:
        task = pool.submit(gain.set, {"profile": "hard"})
        assert arm.entered.wait(1)
        assert not gain.get()["applied"]
        assert service.Step(pb.StepRequest(), context()).status == "BUSY"
        assert service.Reset(pb.ResetRequest(mode="home"), context()).status == "BUSY"
        arm.release.set()
        assert task.result(timeout=1)["applied"]


def load_rci():
    root = Path(__file__).resolve().parents[2] / "rci-cc-vla-v2"
    spec = importlib.util.spec_from_file_location("rci_gain_integration", root / "policy_inference_interface/controller_gain_profiles.py")
    selection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selection)
    # Use the actual RCI client module, without its conflicting core package.
    hand_spec = importlib.util.spec_from_file_location("core.hand_types", root / "core/hand_types.py")
    hand = importlib.util.module_from_spec(hand_spec)
    hand_spec.loader.exec_module(hand)
    sys.modules["core.hand_types"] = hand
    spec = importlib.util.spec_from_file_location("actual_rci_robot_client", root / "core/robot_env_client.py")
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    return selection, client.RobotEnvClient


def test_actual_rci_loopback_bilateral_cache_and_partial_failure():
    selection_module, client_class = load_rci()
    services, servers, envs = [], [], []
    try:
        for side in ["left", "right"]:
            service, gain = rig()
            service.arm_side = side
            server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
            rpc.add_RobotEnvServicer_to_server(service, server)
            add_rpc(server, gain)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            servers.append(server)
            services.append(service)
            env = client_class.__new__(client_class)
            env.robot_ip, env.robot_port = "127.0.0.1", port
            env.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            env.stub = rpc.RobotEnvStub(env.channel)
            env._rpc_timeout = 30
            env._robot_config = None
            envs.append(env)
            assert env.stub.Reset(pb.ResetRequest(mode="home"), timeout=2).status == "SUCCESS"
        runner = SimpleNamespace(robots_connected=True, env1=envs[0], env2=envs[1])
        selector = selection_module.ControllerGainSelection()
        scopes = {}
        for name in ["base", "soft", "hard", "base"]:
            operation = selector.begin(runner, profile=name)
            assert selector.status(runner)["start_block"]
            assert selector.execute(operation)["phase"] == "ready"
            assert not selector.status(runner)["start_block"]
            scope = json.dumps(selection_module.calibration_robot_configs(envs), sort_keys=True)
            if name in scopes:
                assert scope == scopes[name]
            scopes[name] = scope
            for env in envs:
                env._robot_config = None
            assert json.dumps(selection_module.calibration_robot_configs(envs), sort_keys=True) == scope
        assert len(set(scopes.values())) == 3
        services[1]._robot.arm.failure = "simulated firmware save failure"
        result = selector.execute(selector.begin(runner, profile="hard"))
        assert result["phase"] == "error"
        assert selector.status(runner)["start_block"]
        assert services[0]._controller_gain_profiles.get()["applied"]
        assert not services[1]._controller_gain_profiles.get()["applied"]
        with pytest.raises(ValueError):
            selection_module.calibration_robot_configs(envs)
    finally:
        for env in envs:
            env.channel.close()
        for server in servers:
            server.stop(0).wait()


def test_actual_rci_set_timeout_preserves_quick_and_explicit_timeouts():
    _, client_class = load_rci()
    timeouts = []
    client = client_class.__new__(client_class)
    client._rpc_timeout = 30
    client.channel = SimpleNamespace(unary_unary=lambda *a, **kw:
        lambda req, timeout: timeouts.append(timeout) or {})
    client.controller_gain_profile_rpc("Get", {})
    client.controller_gain_profile_rpc("Set", {"profile": "hard"})
    client.controller_gain_profile_rpc("Set", {"profile": "hard"}, timeout_s=2)
    assert timeouts == [30, 180, 2]


def test_persisted_nonbase_is_read_without_startup_write():
    service, gain = rig()
    service._robot.arm.p = [.5] * 7
    assert gain.get()["profile"] == "soft"
    assert not gain.get()["applied"]
    reset(service)
    assert gain.get()["applied"]
    assert not service._robot.arm.calls


@pytest.mark.parametrize("p", [[1.] * 6, [float("nan")] * 7, [5.] * 7])
def test_invalid_pid_readback_cannot_verify(p):
    service, gain = rig()
    service._robot.arm.p = p
    reset(service)
    assert not gain.get()["applied"]
    assert not service._robot.arm.calls


def test_unsupported_sdk_has_no_automatic_mutation():
    service, gain = rig()
    del service._robot.arm
    service._robot.arm = object()
    assert not gain.get()["supported"]
    reset(service)
    with pytest.raises(GainProfileBusy, match="SDK"):
        gain.set({"profile": "base"})


def test_rpc_deadline_does_not_falsely_confirm_inflight_firmware_apply():
    service, gain = rig()
    reset(service)
    service._robot.arm.release = threading.Event()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    add_rpc(server, gain)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    call = channel.unary_unary("/robotenv.ControllerGainProfiles/Set",
        request_serializer=lambda value: json.dumps(value).encode(), response_deserializer=json.loads)
    try:
        with pytest.raises(grpc.RpcError) as error:
            call({"profile": "hard"}, timeout=.05)
        assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert not gain.get()["applied"]
        service._robot.arm.release.set()
    finally:
        service._robot.arm.release.set()
        channel.close()
        server.stop(2).wait()


@pytest.mark.skipif(os.environ.get("RUN_GAIN_SLOW_RPC") != "1", reason="explicit 31-second transport check")
def test_actual_rci_set_survives_more_than_old_30_second_timeout():
    _, client_class = load_rci()
    service, gain = rig()
    reset(service)
    original = service._robot.arm.set_pid
    def delayed(p):
        time.sleep(31)
        return original(p)
    service._robot.arm.set_pid = delayed
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    add_rpc(server, gain)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    env = client_class.__new__(client_class)
    env.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    env._rpc_timeout = 30
    try:
        start = time.monotonic()
        assert env.controller_gain_profile_rpc("Set", {"profile": "hard"})["applied"]
        assert time.monotonic() - start >= 31
    finally:
        env.channel.close()
        server.stop(0).wait()


def real_worker(service):
    service._control_loop_stop = threading.Event()
    service._control_loop_hz = 100
    for name in ["_start_control_loop", "_stop_control_loop", "_control_loop_run"]:
        setattr(service, name, MethodType(getattr(VegaRobotEnvService, name), service))
    entered, release = threading.Event(), threading.Event()
    first = [True]
    def tick():
        if first[0]:
            first[0] = False
            entered.set()
            release.wait(10)
    service._robot.execute_interpolated_tick = tick
    service._start_control_loop()
    assert entered.wait(1)
    return service._control_loop_thread, release


def cleanup_workers(service, release):
    release.set()
    service._control_loop_stop.set()
    for thread in service._gain_control_loop_threads:
        thread.join(timeout=1)


def test_worker_timeout_then_exit_and_reset_restarts_dispatch():
    service, gain = rig()
    reset(service)
    worker, release = real_worker(service)
    try:
        with pytest.raises(GainProfileBusy, match="worker"):
            gain.set({"profile": "hard"})
        release.set()
        worker.join(timeout=1)
        assert not worker.is_alive()
        reset(service)
        assert service._control_loop_thread.is_alive()
        assert service._control_loop_thread is not worker
        assert gain.set({"profile": "hard"})["applied"]
        assert service._control_loop_thread.is_alive()
    finally:
        cleanup_workers(service, release)


def test_reset_recovery_cannot_hide_surviving_old_worker_from_next_set():
    service, gain = rig()
    reset(service)
    worker, release = real_worker(service)
    try:
        with pytest.raises(GainProfileBusy, match="worker"):
            gain.set({"profile": "hard"})
        reset(service)  # Legacy Reset may replace reference after its own join.
        assert worker.is_alive()
        assert service._control_loop_thread is not worker
        with pytest.raises(GainProfileBusy, match="worker"):
            gain.set({"profile": "hard"})
        assert not service._robot.arm.calls
        release.set()
        worker.join(timeout=1)
        reset(service)
        assert gain.set({"profile": "hard"})["applied"]
    finally:
        cleanup_workers(service, release)


def test_slow_get_does_not_block_actual_step():
    service, gain = rig()
    reset(service)
    entered, release = threading.Event(), threading.Event()
    original = service._robot.arm.get_pid
    def delayed_get():
        entered.set()
        assert release.wait(2)
        return original()
    service._robot.arm.get_pid = delayed_get
    with futures.ThreadPoolExecutor() as pool:
        query = pool.submit(gain.get)
        assert entered.wait(1)
        step = pool.submit(service.Step, pb.StepRequest(action_space="cartesian_delta", action=[0.] * 7), context())
        try:
            assert step.result(timeout=.5).status == "SUCCESS"
        finally:
            release.set()
        query.result(timeout=1)


def test_stationary_refusal_preserves_previous_base_motion():
    service, gain = rig()
    reset(service)
    service._robot.get_robot_state = lambda: ({"joint_velocities": [.5] * 7}, {})
    with pytest.raises(GainProfileBusy, match="stationary"):
        gain.set({"profile": "hard"})
    assert gain.get()["applied"]
    gain.before_step()  # No spurious Base motion latch for a rejected write.
    assert not service._robot.arm.calls


@pytest.mark.parametrize("source", ["pid", "robot_state"])
def test_prewrite_transport_failure_preserves_installed_motion(source):
    service, gain = rig()
    reset(service)
    gain.set({"profile": "soft"})
    calls = list(service._robot.arm.calls)
    if source == "pid":
        service._robot.arm.read_failure = True
    else:
        def failure():
            raise RuntimeError("state transport timeout")
        service._robot.get_robot_state = failure
    with pytest.raises(RuntimeError):
        gain.set({"profile": "hard"})
    assert gain.profile == "soft" and gain.verified
    gain.before_step()
    assert service._robot.arm.calls == calls


def test_transient_status_get_failure_does_not_latch_motion_failure():
    service, gain = rig()
    reset(service)
    gain.set({"profile": "soft"})
    service._robot.arm.read_failure = True
    assert not gain.get()["applied"]  # Report unknown on this failed query.
    response = service.Step(pb.StepRequest(action_space="cartesian_delta", action=[0.] * 7), context())
    assert response.status == "SUCCESS"
    service._robot.arm.read_failure = False
    assert gain.get()["applied"] and gain.get()["error"] is None
    service._robot.arm.p = [2.] * 7  # A real observed mismatch must block.
    assert not gain.get()["applied"]
    with pytest.raises(GainProfileBusy):
        gain.before_step()


def test_reset_waits_for_concurrent_pid_query_and_confirms():
    service, gain = rig()
    reset(service)
    gain.set({"profile": "soft"})
    entered, release = threading.Event(), threading.Event()
    original = service._robot.arm.get_pid
    first = [True]
    def delayed_get():
        if first[0]:
            first[0] = False
            entered.set()
            assert release.wait(2)
        return original()
    service._robot.arm.get_pid = delayed_get
    with futures.ThreadPoolExecutor() as pool:
        query = pool.submit(gain.get)
        assert entered.wait(1)
        resetting = pool.submit(reset, service)
        time.sleep(.02)
        assert not resetting.done()
        release.set()
        query.result(timeout=1)
        resetting.result(timeout=1)
    assert gain.get()["applied"]
    gain.before_step()


def test_invalid_reset_mode_does_not_erase_installed_verification():
    service, gain = rig()
    reset(service)
    gain.set({"profile": "soft"})
    assert service.Reset(pb.ResetRequest(mode="invalid"), context()).status != "SUCCESS"
    assert gain.get()["applied"]
    gain.before_step()


def test_step_crossing_gain_change_discards_old_prestate_command():
    service, gain = rig()
    reset(service)
    entered, release = threading.Event(), threading.Event()
    original = service._robot.get_robot_state
    first = [True]
    commands = []
    service._robot.update_command = lambda *a, **kw: commands.append(a)
    def state():
        if first[0]:
            first[0] = False
            entered.set()
            assert release.wait(2)
        return original()
    service._robot.get_robot_state = state
    with futures.ThreadPoolExecutor() as pool:
        step = pool.submit(service.Step, pb.StepRequest(action_space="cartesian_delta", action=[0.] * 7), context())
        assert entered.wait(1)
        assert gain.set({"profile": "hard"})["applied"]
        release.set()
        assert step.result(timeout=1).status == "BUSY"
    assert not commands


def test_concurrent_get_coalesces_without_busy_error():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    entered = threading.Event()
    release = threading.Event()
    original_get_pid = arm.get_pid
    get_calls = 0

    def slow_get_pid():
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            entered.set()
            assert release.wait(2)
        return original_get_pid()

    arm.get_pid = slow_get_pid
    with futures.ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(gain.get)
        assert entered.wait(1)
        others = [pool.submit(gain.get) for _ in range(2)]
        deadline = time.monotonic() + 2
        while True:
            with gain._lock:
                waiters = gain._inflight_get["waiters"] if gain._inflight_get else 0
            if waiters == 2:
                break
            assert time.monotonic() < deadline
            time.sleep(0.005)
        release.set()
        results = [first.result(timeout=2)] + [f.result(timeout=2) for f in others]

    assert all(r["applied"] is True and r["error"] is None for r in results)
    assert get_calls == 1


def test_set_waits_for_inflight_get_instead_of_failing_busy():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    entered = threading.Event()
    release = threading.Event()
    waiting_for_pid = threading.Event()
    original_get_pid = arm.get_pid
    first = [True]

    class TrackingLock:
        def __init__(self, inner):
            self._inner = inner
        def acquire(self, *args, **kwargs):
            if args == () and kwargs == {"timeout": 2.0}:
                waiting_for_pid.set()
            return self._inner.acquire(*args, **kwargs)
        def release(self):
            return self._inner.release()

    gain._pid_lock = TrackingLock(gain._pid_lock)

    def slow_first_get_pid():
        if first[0]:
            first[0] = False
            entered.set()
            assert release.wait(2)
        return original_get_pid()

    arm.get_pid = slow_first_get_pid
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_get = pool.submit(gain.get)
        assert entered.wait(1)
        fut_set = pool.submit(gain.set, {"profile": "soft"})
        assert waiting_for_pid.wait(1)
        release.set()
        res_get = fut_get.result(timeout=2)
        res_set = fut_set.result(timeout=2)

    assert res_get["error"] is None
    assert res_set["applied"] is True
    assert res_set["profile"] == "soft"


def test_set_waiting_for_pid_does_not_block_step_admission():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    entered = threading.Event()
    release = threading.Event()
    waiting_for_pid = threading.Event()
    original_get_pid = arm.get_pid
    first = [True]

    class TrackingLock:
        def __init__(self, inner):
            self._inner = inner
        def acquire(self, *args, **kwargs):
            if args == () and kwargs == {"timeout": 2.0}:
                waiting_for_pid.set()
            return self._inner.acquire(*args, **kwargs)
        def release(self):
            return self._inner.release()

    gain._pid_lock = TrackingLock(gain._pid_lock)

    def slow_first_get_pid():
        if first[0]:
            first[0] = False
            entered.set()
            assert release.wait(2)
        return original_get_pid()

    arm.get_pid = slow_first_get_pid
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_get = pool.submit(gain.get)
        assert entered.wait(1)
        fut_set = pool.submit(gain.set, {"profile": "soft"})
        assert waiting_for_pid.wait(1)
        # Set is parked on the PID lock; Step admission and the command lock
        # must remain immediately available.
        assert service._force_calibration_admission_lock.acquire(blocking=False)
        service._force_calibration_admission_lock.release()
        assert service._cmd_lock.acquire(blocking=False)
        service._cmd_lock.release()
        release.set()
        fut_get.result(timeout=2)
        fut_set.result(timeout=2)


def test_set_refused_before_reset_does_not_wait_for_pid_lock():
    service, gain = rig()
    reset(service)
    with gain._lock:
        gain.reset_ready = False

    class NoAcquireLock:
        def acquire(self, *args, **kwargs):
            raise AssertionError("refused Set must not wait for the PID lock")
        def release(self):
            raise AssertionError("refused Set must not touch the PID lock")

    gain._pid_lock = NoAcquireLock()
    with pytest.raises(GainProfileBusy, match="Reset"):
        gain.set({"profile": "soft"})


def test_only_one_set_waits_for_pid_lock():
    service, gain = rig()
    reset(service)
    waiting, release = threading.Event(), threading.Event()
    inner = gain._pid_lock

    class ParkingLock:
        def acquire(self, *args, **kwargs):
            if kwargs == {"timeout": 2.0}:
                waiting.set()
                assert release.wait(2)
            return inner.acquire(*args, **kwargs)
        def release(self):
            return inner.release()

    gain._pid_lock = ParkingLock()
    with futures.ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(gain.set, {"profile": "soft"})
        assert waiting.wait(1)
        with pytest.raises(GainProfileBusy, match="in progress"):
            gain.set({"profile": "hard"})
        release.set()
        assert first.result(timeout=2)["profile"] == "soft"


def test_set_expired_while_waiting_for_pid_does_not_write():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    set_calls = []
    original_set_pid = arm.set_pid
    arm.set_pid = lambda target: set_calls.append(target) or original_set_pid(target)
    expired = SimpleNamespace(is_active=lambda: False, time_remaining=lambda: 0)
    with pytest.raises(GainProfileBusy, match="expired"):
        gain.set({"profile": "soft"}, expired)
    assert not set_calls
    assert gain.get()["profile"] == "base"


def test_get_after_shutdown_does_not_query_sdk():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    calls = []
    original_get_pid = arm.get_pid
    arm.get_pid = lambda: calls.append(1) or original_get_pid()
    gain.shutdown()
    state = gain.get()
    assert state["applied"] is False and "shutting down" in state["error"]
    assert not calls


def test_set_expiring_after_pid_lock_does_not_write():
    service, gain = rig()
    reset(service)
    arm = service._robot.arm
    set_calls = []
    original_set_pid = arm.set_pid
    arm.set_pid = lambda target: set_calls.append(target) or original_set_pid(target)
    checks = iter([True, False])  # alive after lock wait, expired before write
    ctx = SimpleNamespace(is_active=lambda: next(checks, False), time_remaining=lambda: None)
    with pytest.raises(GainProfileBusy, match="expired"):
        gain.set({"profile": "soft"}, ctx)
    assert not set_calls
    assert gain.get()["profile"] == "base"


def test_firmware_quantized_readback_verifies_and_is_stable():
    # Field readback on ds-teleop-0004-10: integer firmware P (187 -> 375).
    quantized = [2.0, 2.0] + [375 / 187] * 5
    service, gain = rig()
    arm = service._robot.arm
    original_set = arm.set_pid

    def quantizing_set(p):
        response = original_set(p)
        arm.p = list(quantized)
        return dict(response, p=list(quantized))

    arm.set_pid = quantizing_set
    reset(service)
    state = gain.set({"profile": "hard"})
    assert state["applied"] and state["error"] is None
    assert gain.get()["applied"] and gain.get()["error"] is None
    reset(service)
    assert gain.get()["applied"]
    assert len(arm.calls) == 1  # Quantized readback is not rewritten.



def test_dropped_joint_write_is_rewritten_and_arm_reenabled():
    # Field 0004-10 (12/09, 12/10): set_pid acks success but one joint keeps its
    # old multiplier, and the factory-mode save leaves the arm DISABLED.
    service, gain = rig()
    arm = service._robot.arm
    arm.p = [.5] * 7
    arm.drop_joint_writes = 1
    reset(service)
    state = gain.set({"profile": "hard"})
    assert state["applied"] and state["factory_p_multipliers"] == [2.] * 7
    assert len(arm.calls) == 2
    assert arm.operation == 2 and arm.mode_calls == 1
    gain.before_step()


def test_persistent_dropped_joint_stops_after_bounded_rewrites_and_reenables():
    service, gain = rig()
    arm = service._robot.arm
    arm.p = [.5] * 7
    arm.drop_joint_writes = 99
    reset(service)
    with pytest.raises(RuntimeError, match="mismatch"):
        gain.set({"profile": "hard"})
    assert len(arm.calls) == 3
    assert arm.operation == 2  # Re-enabled in place even though verification failed.
    with pytest.raises(GainProfileBusy):
        gain.before_step()


def test_arm_left_disabled_after_write_is_reported(monkeypatch):
    module = sys.modules[ControllerGainProfiles.__module__]
    monkeypatch.setattr(module, "ARM_ENABLE_TIMEOUT_S", .3)
    monkeypatch.setattr(module, "ARM_ENABLE_HOLD_S", 0)
    service, gain = rig()
    arm = service._robot.arm
    arm.enable_works = False
    reset(service)
    with pytest.raises(RuntimeError, match="not enabled"):
        gain.set({"profile": "hard"})
    assert not gain.get()["applied"]
    with pytest.raises(GainProfileBusy):
        gain.before_step()


def test_no_write_means_no_mode_change():
    service, gain = rig()
    reset(service)
    gain.set({"profile": "base"})  # Already 1.0: no firmware write.
    assert service._robot.arm.calls == [] and service._robot.arm.mode_calls == 0


def test_reset_timeout_on_disabled_arm_fails_instead_of_reporting_reached(monkeypatch):
    service, gain = rig()
    arm = service._robot.arm
    arm.operation = 1
    arm._send_position_command = lambda q: None  # Disabled arm ignores commands.
    service._RESET_TIMEOUT_S = .05
    service._RESET_CMD_HZ = 200.
    with pytest.raises(RuntimeError, match="not enabled"):
        VegaRobotEnvService._move_incremental(service, np.ones(7))
    arm.operation = 2  # Enabled but slow: original warning-only behavior is kept.
    VegaRobotEnvService._move_incremental(service, np.ones(7))


def test_ignored_first_enable_request_is_retried(monkeypatch):
    # Field 0004-10 12/10 13:14: first mode request after a save was ignored.
    module = sys.modules[ControllerGainProfiles.__module__]
    monkeypatch.setattr(module, "ARM_ENABLE_TIMEOUT_S", .3)
    monkeypatch.setattr(module, "ARM_ENABLE_HOLD_S", 0)
    service, gain = rig()
    arm = service._robot.arm
    arm.ignore_enables = 1
    reset(service)
    assert gain.set({"profile": "hard"})["applied"]
    assert arm.operation == 2 and arm.mode_calls == 2
