# Vega gain profiles — approved implementation contract

Owner confirmed 2026-12-07: implement Vega now and locally validate Franka and
Vega RCI↔RobotEnv connections and deployment packages; stop before deployment.
Soft/Base/Hard are factory P multipliers 0.5/1/2 on seven arm joints. D and I
remain unchanged: the existing SDK supports P only. This is NOT Franka's
constant nominal damping-ratio experiment.

Authority: existing branch refactor/vega-force-calibration-clean-v2 at
9d5c8e64939e08532ec1e1bb6058398d19086740, Arm.set_pid/get_pid and deployed
RobotEnv control paths. set_pid persists in firmware, taking about 40 s with a
45 s SDK timeout; no such hardware call may run during this local work.

## Modules / preservation

1. Vega server: common JSON gain Get/Set; physical Reset qualification,
   stationary seven-joint velocity <=0.01 rad/s, command/calibration ownership;
   pause and confirm interpolation worker stop before firmware writes; verify
   readback; record installed P profile. No writes during startup/Get/Reset.
   Attempted but failed writes and observed coefficient mismatches block Step
   until explicit recovery verification. Read-only transport failures report
   unknown to the caller but do not erase the last installed profile or stop
   an active episode. Pre-write failures do not change installed state.
2. Local integration/release verification: real RCI client/selector connected
   to local gRPC servers using actual server handlers and fake hardware only;
   bilateral readiness, cache split/reuse, failure/timeout, recording, and built
   artifact installation/import checks. Existing RCI quick-RPC timeout is 30 s,
   so only gain Set must receive a sufficient bounded timeout (75 s).

Preserve existing Base commands, Hz, IK, action units/frames, interpolation,
gripper, calibration equations/artifact bytes, model/config/jobs and branches.
Gain-specific cache keys are an approved extension; old caches are not deleted,
but first use under this interface requires gain-scoped calibration once.
No actual deployment, restart, hardware API mutation, firmware flash, or motion.
Do not create branches. Preserve pre-existing untracked uv.lock.

## Checklist

- [x] Exact factory-referenced P values; D/I untouched; no compound scaling.
- [x] Read-only current state; no silent startup write; unsupported SDK clear.
- [x] Reset vs current; Step invalidates eligibility; standstill admission.
- [x] Reset/Step/calibration/tick exclusion while applying; worker-stop check.
- [x] Attempted failed/mismatched write latches Step; failed queries/pre-write
  refusals preserve prior installed state. Recovery is explicit.
- [x] Stable GetConfig + live Get/Step identity; no cache alias on reconnect.
- [x] Actual generic RCI bilateral Get/Set; Start blocked on partial failure.
- [x] Focused and existing regressions; fixed source snapshot; four reviews.
- [x] Franka and Vega local gRPC tests and reproducible package checks.

Hardware verification of physical stiffness is explicitly not claimed.

## Pre-review evidence

Existing Vega tests before implementation: 176 passed. New focused tests 30
passed; complete ordinary Vega suite 206 passed before the additional explicit
31-second Set transport test. Franka full suite including actual loopback RCI
test: 164 passed. Existing RCI relevant tests: 46 passed; UI Node test passed.
Only fake hardware is invoked. Local dependency environment lives outside the
repos at artifacts/vega_gain_profiles_261207/venv. Test command:
`RUN_GAIN_SLOW_RPC=1 PYTHONPATH=src:src/dexcontrol PYTHONNOUSERSITE=1
../../artifacts/vega_gain_profiles_261207/venv/bin/python -m pytest -q tests`.

RCI-only source deviation: core/robot_env_client.py gain Set default deadline
75 s; Get and all other RPC deadlines unchanged. Actual SDK set_pid uses
wait_for_service(5 s) plus call(45 s); 75 s accommodates readback too.
No RCI algorithm/UI/calibration code changes. Franka production code stays
byte-identical to its independently approved R2 manifest; one new transport
test is added. The RCI and Vega wheels have built; final installed-artifact
validation and final review closure remain pending.

## R1 findings adjudicated / R2

- Contract Codex P1 (class a): reproduced live interpolation worker disappearing
  from the current reference through Reset timeout/replacement. Gain admission
  now retains independently tracked workers created by the existing loop start;
  all must stop before a firmware write. Legacy Reset join/timing is unchanged.
- Cold Codex P2 / Sonnet integration high (class a): reproduced retained worker
  exiting after timeout but preventing restart. Gain-only recovery clears dead
  references and resumes dispatch; ordinary loop-start semantics stay intact.
- Cold Codex P2 / both Sonnet (class b): reproduced slow PID Get blocking Step
  through shared state lock. Hardware queries use a separate lock; actual Step
  runs during a blocked hardware Get without waiting for that query.
- Sonnet pre-write refusal (class b): standstill/worker admission refusals no
  longer latch a new motion failure when no write occurred. Firmware failures
  or unverifiable readbacks still latch unverified state until explicit recovery.
- Sonnet stale Step/Reset window (class a): gain-operation generation checks
  discard operations whose pre-state/admission began before an overlapping Set.
  Calibration claim also rejects an overlapping gain generation.
- 75 s Set stays bounded: SDK Get uses up to 5+5 s, Set up to 5+45 s,
  stop join 2 s; ~72 s worst case. A firmware Set is not pre-empted by Reset.
  Deadline/failure never implies rollback; explicit readback/reconfirmation is
  required. Tests exercise a >30 s call and real local deadline expiry.

R2 complete Vega suite: 212 passed, including 31-second transport test and real
worker timeout/Reset recovery. Franka 164 passed again. RCI 46 + Node UI passed.

## Local release evidence

Franka wheel and RCI wheel were built and installed into separate temporary
targets. The installed RCI client/selector and installed Franka handlers passed
bilateral RPC, all profiles, cache split/reuse, reconnect, Step recording and
partial-failure Start blocking.

Vega production deployment is source sync plus editable install. The existing
standalone wheel omits root-level proto/examples; do NOT deploy that wheel
alone. Rather than changing unrelated packaging conventions, local validation
reproduces the authoritative deployment layout: 197 tracked/new source files
staged (excluding pre-existing user uv.lock), including proto and examples,
then isolated editable install. Staged installed Vega handlers and installed
RCI client passed the same end-to-end checks. No live robot was constructed.
Evidence: workspace artifacts/vega_gain_profiles_261207/
installed-{franka,vega}-acceptance.json and vega-release-source-manifest.json.

## R2 findings adjudicated / R3

- Both Sonnet: pre-write transport/state-query exceptions must not invalidate
  an unchanged controller (class b). A write-attempt flag now restores the prior
  confirmed profile for every pre-write refusal, not only admission exceptions.
- Integration Sonnet: ordinary RCI status polling reaches live PID Get. A
  transient read error previously latched Step off indefinitely (class b).
  Failed reads now return applied=false/error for that query while preserving
  last installed confirmation. A successful coefficient mismatch still latches
  unverified. A subsequent successful matching query clears transient errors.
- Both Sonnet: Reset readback must not spuriously fail behind a UI query
  (class a). Internal Reset readback waits up to 12 s for the separate PID lock
  and uses its own observed result, not a shared stale flag. No Step lock is
  held during hardware Get. Existing SDK query then has its existing timeout.
- Invalid Reset mode no longer invalidates gain verification (class b). A real
  failed physical Reset still invalidates it intentionally, as on Franka.
- Recorded profile fields mean last confirmed installation, not a fresh PID
  hardware query per Step. Default pre-first-query fields remain explicitly
  applicable=false/verified=false, never a claim of confirmed factory Base.
- Reset can include added PID-readback latency; original motion/join timing
  and control laws are unchanged. A rare Step crossing Set may wait for the
  admission lock but its old-generation command is discarded, never executed.
  Nonblocking rewrites of ordinary Step admission are not required here.

## Final R3 acceptance

All four independent read-only reviews closed GO on the R3 manifest: Codex
contract/test audit, Sonnet numerical audit, Sonnet integration/operations,
and isolated contextless Codex cold review. No unresolved blocking findings.
Primary rerun saved raw outputs: Vega216, Franka164, RCI46, NodeUI1 all passed;
both installed/staged gRPC checks passed; all manifest checks passed. Franka
production remains identical to its earlier approved R2. Source, tests and
package contents were frozen and compared, not inferred from build success.

Remaining review notes accepted without adjacent production changes:
- Existing Reset completion means acknowledged existing Reset plus measured
  standstill at Set, not independently verified target arrival. Preserve legacy
  Reset cancel/timeout semantics. A physical Reset invalidates confirmation;
  failed Reset/readback intentionally requires explicit recovery.
- Treat entry into SDK Set as a write attempt, including a possible SDK service
  preflight error. No automatic rollback or hidden retries. A polling Get may
  cause retryable Set-busy; partial success always blocks Start.
- Vega P persists in firmware. On every new session, Refresh current gains,
  then Reset and explicitly Apply the intended profile before calibration/Start.
  Never assume a restart restores factory Base. UI auto-refresh/hardening is not
  part of this module. Calibration files are preserved but gain-scoped keys
  require first-time fitting, as approved.
- Firmware mode/enable after save, physical stiffness and encoder-noise limits
  require supervised hardware acceptance. Stop timeout must accommodate the
  acknowledged firmware operation before any real deployment is scheduled.

Final evidence: workspace artifacts/vega_gain_profiles_261207/READINESS.md,
acceptance.json, final-checks.json, final-*.log, review Sonnet *-r3.jsonl,
source manifests and installed acceptance JSON. Codex reports remain in task
agent records. No commit/push/deploy/restart/physical motion was performed.
