"""Factory-referenced Vega P profiles behind the common RobotEnv JSON RPC.

The SDK persists P multipliers in firmware. D/I are not writable through this
SDK. Local tests replace the hardware boundary; importing never writes gains.
"""
from copy import deepcopy
import json
import logging
import os
import threading
import time

import grpc
import numpy as np


SCALES = {"soft": 0.5, "base": 1.0, "hard": 2.0}
# Firmware stores integer P gains, so the multiplier read back is quantized
# (e.g. factory P 187 x 2.0 is saved as 375 -> 2.0053). Profiles are 2x apart,
# so a 1% tolerance absorbs quantization without confusing profiles.
P_READBACK_RTOL = 0.01


def p_matches(measured, scale):
    return bool(np.allclose(measured, [scale] * 7, rtol=P_READBACK_RTOL, atol=1e-6))


# One write + up to two rewrites (~40 s each); RCI Set timeout covers this.
PID_WRITE_ATTEMPTS = 3
ARM_ENABLE_TIMEOUT_S = 3.0
ARM_ENABLE_HOLD_S = 1.0
ARM_ENABLE_ATTEMPTS = 4
ARM_OPERATION_ENABLED = 2  # dexcomm OperationalStatusEnum.ENABLED
EVENT_LOG_PATH = os.path.expanduser("~/vega_gain_events.jsonl")
LOGGER = logging.getLogger("robotenv_vega")


def arm_operation_state(robot, side):
    """Firmware operation state of one arm (2 = ENABLED, 1 = DISABLED); None if unknown."""
    try:
        states = robot.robot.get_component_status(show=False)["states"]
        return int(states[f"{side}_arm"]["operation"])
    except Exception as exc:  # status is diagnostic; never mask the caller's error
        LOGGER.warning("Arm status query failed: %s", exc)
        return None


def _log_event(kind, **fields):
    """Append one gain event to a persistent JSONL file and the server log."""
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), kind=kind, **fields)
    line = json.dumps(record, default=str)
    LOGGER.info("gain_event %s", line)
    try:
        with open(EVENT_LOG_PATH, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


class GainProfileBusy(RuntimeError):
    pass


def validated_p(response):
    if not isinstance(response, dict) or response.get("success") is not True:
        raise RuntimeError("PID read/write not acknowledged: " + str(response))
    value = np.asarray(response.get("p"), dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or np.any(value < .1) or np.any(value > 4):
        raise RuntimeError("PID readback must contain seven finite factory P multipliers in [0.1,4]")
    return value.tolist()


class ControllerGainProfiles:
    def __init__(self, service):
        self.service = service
        self._lock = threading.RLock()
        self._pid_lock = threading.Lock()
        self.applying = threading.Event()
        self.reset_ready = False
        self.selected = False
        self.verified = False
        self.profile = "base"
        self.measured_p = None
        self.error = None
        self._resume_loop = False
        self._shutdown = threading.Event()
        self._inflight_get = None
        self._set_waiting = False
        self.generation = 0

    def static_config(self):
        return dict(schema="vega-factory-p-profile-v1", profiles=dict(SCALES),
                    baseline="factory_pid", control_path="joint_position_pid",
                    d_policy="unchanged", i_policy="unchanged")

    def _supported(self):
        arm = self.service._robot.arm
        return callable(getattr(arm, "get_pid", None)) and callable(getattr(arm, "set_pid", None))

    def _state(self):
        return dict(self.static_config(), supported=self._supported(),
                    profile=self.profile, applied=bool(self.verified and not self.applying.is_set()),
                    p_multiplier=SCALES[self.profile], factory_p_multipliers=deepcopy(self.measured_p),
                    verification="sdk_pid_readback", error=self.error)

    def get(self, request=None, *, _for_reset=False):
        def result(state, observed=False):
            return (state, observed) if _for_reset else state
        inflight_wait = None
        inflight = None
        with self._lock:
            if not self._supported():
                return result(dict(self._state(), unsupported_reason="SDK has no PID Get/Set interface", applied=False))
            if self.applying.is_set():
                return result(dict(self._state(), applied=False, error="Gain application in progress"))
            if self._shutdown.is_set():
                return result(dict(self._state(), applied=False, error="Server is shutting down"))
            if not _for_reset:
                if self._inflight_get is not None:
                    if self._inflight_get["waiters"] >= 2:
                        return result(dict(self._state(), applied=False, error="PID query is busy"))
                    self._inflight_get["waiters"] += 1
                    inflight_wait = self._inflight_get
                else:
                    inflight = {"done": threading.Event(), "state": None, "observed": False, "waiters": 0}
                    self._inflight_get = inflight
        if inflight_wait is not None:
            if inflight_wait["done"].wait(timeout=1.5) and inflight_wait["state"] is not None:
                return result(deepcopy(inflight_wait["state"]), inflight_wait["observed"])
            with self._lock:
                return result(dict(self._state(), applied=False, error="PID query is busy"))
        # Hardware queries must never hold the short state lock used by Step.
        acquired = False
        out_state = None
        observed = False
        try:
            acquired = self._pid_lock.acquire(timeout=12 if _for_reset else 1.5)
            if not acquired:
                with self._lock:
                    out_state = dict(self._state(), applied=False, error="PID query is busy")
                    return result(out_state, False)
            with self._lock:
                if self._shutdown.is_set():
                    out_state = dict(self._state(), applied=False, error="Server is shutting down")
                    return result(out_state, False)
                if self.applying.is_set():
                    out_state = dict(self._state(), applied=False, error="Gain application in progress")
                    return result(out_state, False)
            try:
                measured = validated_p(self.service._robot.arm.get_pid())
                observed = True
                with self._lock:
                    self.measured_p = measured
                    if not self.selected:
                        for name, scale in SCALES.items():
                            if p_matches(measured, scale):
                                self.profile = name
                                break
                    matches = p_matches(measured, SCALES[self.profile])
                    if not matches:
                        self.verified = False
                        self.error = "PID readback differs from selected profile; Reset and explicitly apply gains"
                    elif self.verified:
                        self.error = None
            except Exception as exc:
                with self._lock:
                    # A read timeout is not evidence the installed coefficients
                    # changed. Report unknown to RCI, but do not stop an ongoing
                    # episode or erase its last confirmed installation.
                    self.error = str(exc)
            with self._lock:
                out_state = dict(self._state(), applied=bool(observed and self.verified))
                return result(out_state, observed)
        finally:
            if inflight is not None:
                with self._lock:
                    if self._inflight_get is inflight:
                        self._inflight_get = None
                    if out_state is None:
                        out_state = dict(self._state(), applied=False, error="PID query is busy")
                    inflight["state"] = deepcopy(out_state)
                    inflight["observed"] = observed
                    inflight["done"].set()
            if acquired:
                self._pid_lock.release()

    def reset_started(self):
        with self._lock:
            self.reset_ready = False
            self.verified = False

    def reset_completed(self):
        state, observed = self.get(_for_reset=True)
        with self._lock:
            self.verified = bool(state["supported"] and observed and state["factory_p_multipliers"] is not None and
                p_matches(state["factory_p_multipliers"], SCALES[self.profile]))
            self.reset_ready = True
            if self.verified:
                self.error = None
                self._resume_worker()

    def _resume_worker(self):
        if not self._resume_loop:
            return
        service = self.service
        workers = getattr(service, "_gain_control_loop_threads", [])
        if any(thread.is_alive() for thread in workers):
            return
        current = service._control_loop_thread
        if current is not None and current.is_alive():
            return
        # Only gain-recovery clears a dead retained reference; ordinary Reset
        # and interpolation timing retain their existing behavior.
        service._control_loop_thread = None
        service._start_control_loop()
        self._resume_loop = False

    def before_step(self, expected_generation=None):
        with self._lock:
            self.reset_ready = False
            if expected_generation is not None and expected_generation != self.generation:
                raise GainProfileBusy("Gain operation overlapped this Step; discard stale command")
            if self.applying.is_set() or (self.selected and not self.verified):
                raise GainProfileBusy("Controller gains unverified; complete Reset and apply gains")

    def record_fields(self):
        # Never perform a slow hardware PID query on the 20 Hz Step path.
        with self._lock:
            return dict(controller_gain_profile=self.profile,
                        controller_gain_control_path="joint_position_pid",
                        controller_gain_profile_applicable=self.measured_p is not None,
                        controller_gain_profile_verified=self.verified,
                        controller_factory_p_multipliers=deepcopy(self.measured_p or []))

    def set(self, request, context=None):
        if not isinstance(request, dict) or set(request) != {"profile"} or request["profile"] not in SCALES:
            raise ValueError('request must contain only profile: soft|base|hard')
        service = self.service
        # Fast refusals first, then wait for an in-flight PID Get *before*
        # taking the Step admission/command locks: a slow firmware read must
        # never stall the 20 Hz Step path. Nothing holds _pid_lock while
        # blocking on admission/_cmd_lock, so this order cannot deadlock.
        with self._lock:
            if self._shutdown.is_set():
                raise GainProfileBusy("Server is shutting down")
            if not self._supported():
                raise GainProfileBusy("SDK has no PID Get/Set interface")
            if not self.reset_ready:
                raise GainProfileBusy("Complete physical Reset before changing gains")
            # At most one Set may wait for the PID lock, so queued Sets cannot
            # occupy the shared gRPC worker pool that Step/Reset also use.
            if self._set_waiting or self.applying.is_set():
                raise GainProfileBusy("Gain application in progress")
            self._set_waiting = True
        try:
            acquired_pid = self._pid_lock.acquire(timeout=2.0)
        finally:
            with self._lock:
                self._set_waiting = False
        if not acquired_pid:
            raise GainProfileBusy("PID query is busy")
        acquired_admission = False
        acquired_command = False
        try:
            # The client may have given up while this Set waited for the PID
            # lock; never start a firmware write for an expired RPC.
            if context is not None and (not context.is_active() or (
                    context.time_remaining() is not None and context.time_remaining() <= 0)):
                raise GainProfileBusy("Set RPC expired while waiting for PID query")
            acquired_admission = service._force_calibration_admission_lock.acquire(blocking=False)
            if not acquired_admission:
                raise GainProfileBusy("Robot command/calibration admission is busy")
            if self._shutdown.is_set():
                raise GainProfileBusy("Server is shutting down")
            if service._force_calibration_owns_robot.is_set():
                raise GainProfileBusy("Force calibration owns robot commands")
            acquired_command = service._cmd_lock.acquire(blocking=False)
            if not acquired_command:
                raise GainProfileBusy("Reset or robot command is active")
            with self._lock:
                if not self._supported():
                    raise GainProfileBusy("SDK has no PID Get/Set interface")
                if not self.reset_ready:
                    raise GainProfileBusy("Complete physical Reset before changing gains")
                self.generation += 1
                self.applying.set()
            thread = service._control_loop_thread
            workers = list(getattr(service, "_gain_control_loop_threads", []))
            if thread is not None and thread not in workers:
                workers.append(thread)
            service._gain_control_loop_threads = [worker for worker in workers if worker.is_alive()]
            self._resume_loop = self._resume_loop or bool(service._gain_control_loop_threads)
            prewrite_refusal = False
            write_attempted = False
            with self._lock:
                previous = (self.profile, self.selected, self.verified,
                            deepcopy(self.measured_p), self.error, self.reset_ready)
            try:
                if service._gain_control_loop_threads:
                    service._stop_control_loop()
                    if any(worker.is_alive() for worker in service._gain_control_loop_threads):
                        # Preserve reference to the still-running worker: do not
                        # start another one or write firmware beneath it.
                        if thread is not None and thread.is_alive():
                            service._control_loop_thread = thread
                        raise GainProfileBusy("Interpolation worker has not stopped")
                state, _ = service._robot.get_robot_state()
                velocity = np.asarray(state["joint_velocities"], dtype=float)
                if velocity.shape != (7,) or not np.isfinite(velocity).all() or np.max(np.abs(velocity)) > .01:
                    raise GainProfileBusy("Robot is not stationary after Reset")
                target = [SCALES[request["profile"]]] * 7
                current = validated_p(service._robot.arm.get_pid())
                with self._lock:
                    self.profile = request["profile"]
                    self.selected = True
                    self.verified = False
                if not p_matches(current, target[0]):
                    # Recheck right before the firmware write: the deadline may
                    # have passed while stopping the loop / reading state.
                    if context is not None and (not context.is_active() or (
                            context.time_remaining() is not None and context.time_remaining() <= 0)):
                        raise GainProfileBusy("Set RPC expired before PID write")
                    write_attempted = True
                    # Firmware leaves the arm DISABLED after its factory-mode
                    # PID save; re-enable in place whatever the write outcome.
                    try:
                        actual = self._write_pid(target, current, context)
                    except Exception:
                        try:
                            self._reenable_arm()
                        except Exception as enable_exc:
                            LOGGER.error("Re-enable after failed PID write failed: %s", enable_exc)
                        raise
                    self._reenable_arm()
                else:
                    actual = current  # Already read back; no write occurred.
                with self._lock:
                    self.measured_p = actual
                    if not p_matches(actual, target[0]):
                        raise RuntimeError("PID verification mismatch after apply")
                    self.verified = True
                    self.error = None
            except Exception as exc:
                with self._lock:
                    if not write_attempted:
                        # No controller mutation: leave the previous confirmed
                        # profile intact for all pre-write failures/refusals.
                        (self.profile, self.selected, self.verified,
                         self.measured_p, self.error, self.reset_ready) = previous
                        prewrite_refusal = True
                    else:
                        self.selected = True
                        self.verified = False
                        self.reset_ready = False
                        self.error = str(exc)
                raise
            finally:
                with self._lock:
                    self.applying.clear()
                    if self.verified or prewrite_refusal:
                        self._resume_worker()
            with self._lock:
                return self._state()
        finally:
            if acquired_pid:
                self._pid_lock.release()
            if acquired_command:
                service._cmd_lock.release()
            if acquired_admission:
                service._force_calibration_admission_lock.release()

    def _write_pid(self, target, before, context):
        """Write P and read back; rewrite when firmware drops joints.

        Observed on Vega firmware: set_pid acknowledges success while ~1 in 20
        writes leaves a single joint at its previous multiplier.
        """
        arm = self.service._robot.arm
        actual = None
        for attempt in range(1, PID_WRITE_ATTEMPTS + 1):
            if attempt > 1 and context is not None and (not context.is_active() or (
                    context.time_remaining() is not None and context.time_remaining() <= 0)):
                break
            response = arm.set_pid(target)
            _log_event("pid_write", side=self._side(), attempt=attempt, target=target[0],
                       before=before, response=response)
            if not isinstance(response, dict) or response.get("success") is not True:
                raise RuntimeError("PID write not acknowledged: " + str(response))
            actual = validated_p(arm.get_pid())
            _log_event("pid_readback", side=self._side(), attempt=attempt, target=target[0],
                       readback=actual, match=p_matches(actual, target[0]))
            if p_matches(actual, target[0]):
                break
            LOGGER.warning("PID readback %s != %s after write %d/%d; rewriting",
                           actual, target[0], attempt, PID_WRITE_ATTEMPTS)
            before = actual
        return actual

    def _side(self):
        return getattr(self.service, "arm_side", "?")

    def _reenable_arm(self):
        """Re-enable position mode in place after a firmware PID save.

        Pending command state is cleared and the motion manager is synced to
        the measured pose first, so enabling holds the current position and
        commands no motion. Raises if the arm does not report ENABLED.
        """
        robot = self.service._robot
        pose = np.asarray(robot.arm.get_joint_pos(), dtype=np.float64)
        robot.reset_filter_state()
        robot.sync_motion_manager_with_arm(pose)
        state = None
        for attempt in range(1, ARM_ENABLE_ATTEMPTS + 1):
            # Firmware sometimes ignores the first mode request right after a
            # PID save (0004-10, 12/10 13:14); re-request and require that
            # ENABLED holds briefly instead of trusting a single sample.
            robot.arm.set_modes(["position"] * 7)
            state = self._wait_operation(robot, ARM_OPERATION_ENABLED, ARM_ENABLE_TIMEOUT_S)
            if state == ARM_OPERATION_ENABLED:
                time.sleep(ARM_ENABLE_HOLD_S)
                state = arm_operation_state(robot, self._side())
            _log_event("arm_reenable", side=self._side(), attempt=attempt, operation=state)
            if state == ARM_OPERATION_ENABLED:
                return
        raise RuntimeError(f"Arm not enabled after PID write (operation={state}); restart robot server")

    def _wait_operation(self, robot, wanted, timeout_s):
        deadline = time.monotonic() + timeout_s
        while True:
            state = arm_operation_state(robot, self._side())
            if state == wanted or time.monotonic() >= deadline:
                return state
            time.sleep(0.2)

    def shutdown(self):
        self._shutdown.set()
        # Let an acknowledged firmware operation finish before closing its SDK.
        with self.service._force_calibration_admission_lock:
            pass
        # Drain an in-flight PID Get; later Gets observe the shutdown flag.
        if self._pid_lock.acquire(timeout=12):
            self._pid_lock.release()


def add_rpc(server, profiles):
    def set_profile(request, context):
        try:
            return profiles.set(request, context)
        except (ValueError, TypeError) as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except GainProfileBusy as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def handler(method):
        return grpc.unary_unary_rpc_method_handler(method, request_deserializer=json.loads,
            response_serializer=lambda value: json.dumps(value, allow_nan=False).encode())
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        "robotenv.ControllerGainProfiles", {
            "Get": handler(lambda request, context: profiles.get()),
            "Set": handler(set_profile),
        }),))
