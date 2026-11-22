# Existing Vega absolute-target implementation port

Approved outcome: reuse existing `feat/vega-target-cartesian` implementation
(`f3c9c80` plus relative-import fix `41dd62f`) on the existing Replay server
branch `refactor/vega-force-calibration-clean-v2`. No new branch, RCI workaround,
deployment, server restart, reset, or physical test is authorized by this port.

Source of truth: the source branch's absolute-target helper, bounded linear and
rotation-vector error, shared IK seed, direct/interpolated routing, robot-frame
absolute-pose conversion, advertisement and action-info semantics. Preserve
current calibration ownership/provider path, existing action-space behavior,
gripper, reset joints/waypoints, control Hz, IK settings and interpolation.
Unrelated untracked `uv.lock` belongs to the existing workspace and is untouched.

Single bounded module: port that implementation and its tests; add focused
integration tests for both dispatch paths, frame conversion and metadata.
Acceptance checklist: helper byte parity to source; direct and interpolated
absolute target dispatch; same-seed bounded error and limits; world/robot pose
conversion; action-info and advertised capability; existing delta/joint paths
and Force calibration regressions unchanged; frozen snapshot and four reviews.

Server deployment requires separate current physical-readiness confirmation.

## Verification (2026-11-22)

- All 170 software tests passed (`tests`, excluding hardware-only
  `test_wuji_current.py`) in an isolated dependency environment. No robot access.
- `git diff --check` passed. Helper SHA256 matches `41dd62f` exactly:
  `a3e95c0e80aa23abfdd18a5dc57d3029bb8451ab07d2f5fcded746dbdbad9e3c`.
- Direct/interpolated target dispatch, legacy delta routing, same FK/IK seed,
  translation/rotation bounds and frame roundtrip have executable tests.
- Four independent read-only Codex reviews (contract, numerical, integration,
  fresh contextless) found no P0/P1 in the pinned implementation.
- Metadata/action-info integration and preservation were checked by source
  comparison; a complete hardware-free Step/action-info assertion is not present.

Nonblocking source semantics retained deliberately (not newly introduced):
action-info recomputes diagnostic IK after dispatch and uses measured pose for
its delta, whereas execution uses command-corrected seed FK. Consequently logged
joint targets/deltas are not necessarily the exact sent command. Euler-component
velocity/TCD normalization also does not exactly preserve physical-angle clipping
for mixed-axis rotations. These are pre-existing source reporting/replay issues,
not a reason to silently redesign this approved reuse port. Do not interpret the
diagnostic representations as exact executed commands. Physical validation and
any correction to those source semantics require a separately approved scope.

Reviewed production SHA256 snapshot:

- server.py: `1c823c3946cbd3eff88b485e77063ba0de0e10210c1322a774616f4de53bfdb5`
- robot.py: `cf398531c57fd70aa9387772fa02e7133043532a7fbcc1b92bc9f25b7f500a30`
- cartesian_target.py: `a3e95c0e80aa23abfdd18a5dc57d3029bb8451ab07d2f5fcded746dbdbad9e3c`
