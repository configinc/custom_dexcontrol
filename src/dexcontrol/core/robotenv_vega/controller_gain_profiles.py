"""Factory-referenced Vega P profiles behind the common RobotEnv JSON RPC.

The SDK persists P multipliers in firmware. D/I are not writable through this
SDK. Local tests replace the hardware boundary; importing never writes gains.
"""
from copy import deepcopy
import json
import threading

import grpc
import numpy as np


SCALES = {"soft": 0.5, "base": 1.0, "hard": 2.0}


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
        with self._lock:
            if not self._supported():
                return result(dict(self._state(), unsupported_reason="SDK has no PID Get/Set interface", applied=False))
            if self.applying.is_set():
                return result(dict(self._state(), applied=False, error="Gain application in progress"))
        # Hardware queries must never hold the short state lock used by Step.
        acquired = self._pid_lock.acquire(timeout=12) if _for_reset else self._pid_lock.acquire(blocking=False)
        if not acquired:
            with self._lock:
                return result(dict(self._state(), applied=False, error="PID query is busy"))
        try:
            observed = False
            try:
                measured = validated_p(self.service._robot.arm.get_pid())
                observed = True
                with self._lock:
                    self.measured_p = measured
                    if not self.selected:
                        for name, scale in SCALES.items():
                            if np.allclose(measured, [scale] * 7, rtol=0, atol=1e-6):
                                self.profile = name
                                break
                    matches = np.allclose(measured, [SCALES[self.profile]] * 7, rtol=0, atol=1e-6)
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
                return result(dict(self._state(), applied=bool(observed and self.verified)), observed)
        finally:
            self._pid_lock.release()

    def reset_started(self):
        with self._lock:
            self.reset_ready = False
            self.verified = False

    def reset_completed(self):
        state, observed = self.get(_for_reset=True)
        with self._lock:
            self.verified = bool(state["supported"] and observed and state["factory_p_multipliers"] is not None and
                np.allclose(state["factory_p_multipliers"], [SCALES[self.profile]] * 7, rtol=0, atol=1e-6))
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

    def set(self, request):
        if not isinstance(request, dict) or set(request) != {"profile"} or request["profile"] not in SCALES:
            raise ValueError('request must contain only profile: soft|base|hard')
        service = self.service
        if not service._force_calibration_admission_lock.acquire(blocking=False):
            raise GainProfileBusy("Robot command/calibration admission is busy")
        acquired_command = False
        acquired_pid = False
        try:
            if self._shutdown.is_set():
                raise GainProfileBusy("Server is shutting down")
            if service._force_calibration_owns_robot.is_set():
                raise GainProfileBusy("Force calibration owns robot commands")
            acquired_command = service._cmd_lock.acquire(blocking=False)
            if not acquired_command:
                raise GainProfileBusy("Reset or robot command is active")
            acquired_pid = self._pid_lock.acquire(blocking=False)
            if not acquired_pid:
                raise GainProfileBusy("PID query is busy")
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
                if not np.allclose(current, target, rtol=0, atol=1e-6):
                    write_attempted = True
                    response = service._robot.arm.set_pid(target)
                    if not isinstance(response, dict) or response.get("success") is not True:
                        raise RuntimeError("PID write not acknowledged: " + str(response))
                    actual = validated_p(service._robot.arm.get_pid())
                else:
                    actual = current  # Already read back; no write occurred.
                with self._lock:
                    self.measured_p = actual
                    if not np.allclose(actual, target, rtol=0, atol=1e-6):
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
            service._force_calibration_admission_lock.release()

    def shutdown(self):
        self._shutdown.set()
        # Let an acknowledged firmware operation finish before closing its SDK.
        with self.service._force_calibration_admission_lock:
            pass


def add_rpc(server, profiles):
    def set_profile(request, context):
        try:
            return profiles.set(request)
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
