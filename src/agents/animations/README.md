# SLAI Animation — initial integration foundation

This first implementation reuses SGEO's validated `slai.animation.v1` tracks and read-only scene evaluation. Kinematics are routed to the SGEO scene (`forward_kinematics`, `solve_ik`, `apply_ik`, `generate_joint_motion`). It does **not** claim rigging, retargeting through the agent, choreography, learned motion, collision avoidance or dynamics.

Implemented: typed request, read-only evaluation, revision-checked edits to SGEO animation, simple bounded edit metadata, timebase/interpolation/playback utilities, config binding, BaseAgent facade, and `analyze_motion` (below).

### Motion generation (`operation: generate_joint_motion`)
Asks the SGEO scene for a joint-motion **proposal**; nothing is written. `payload.end_effector` plus either `target` and `duration` (one goal, ease in and out) or `waypoints: [{time, target: [x, y, z]}, ...]` (strictly increasing positive times, up to 256). SGEO solves position IK for each waypoint in turn, warm-started from the previous pose so the arm stays on one solution branch, and gives every moved joint a shape-preserving cubic through its solved values: it never leaves the range of the two keys it joins, so it cannot overshoot a joint limit, and it is at rest at the ends and at local extrema. Each waypoint is then checked by evaluating the proposed animation at its time (`waypoint_position_errors`, `max_waypoint_error`); a proposal that misses `tolerance` is an error, and the first unsolvable waypoint ends the attempt with `failed_waypoint` and `animation: null`. The result carries `committed: false` and the scene `revision`; commit with `set_animation_v2` and that `expected_revision`, so a scene that changed in between is refused. Scope: position of one end effector within joint limits, on a scene without authored tracks, drivers or constraints. It is not collision-free, not dynamic and not optimal between waypoints. Measured: 1 / 4 / 12 waypoints on a 2-link arm took about 16 / 63 / 184 ms (see the audit report).

### Motion analysis (`operation: analyze_motion`)
Samples the scene's evaluated world transforms (`times`, or `start`/`end`/`step`, or `start_frame`/`end_frame` with optional `fps`) and measures what actually moves: speed, acceleration and angular speed by finite differences on the real, possibly non-uniform, time grid, a per-object summary (path length, peaks with the time they occur), and findings: `position_discontinuity`, `rotation_discontinuity`, `handedness_flip`, `degenerate_scale`, `limit_violation`. A jump is a change many times larger than the object's own neighbourhood, so a step-interpolated track that jumps *by declaration* is reported as `declared_by_track` instead of as a fault. Limits (`max_speed`, `max_acceleration`, `max_angular_speed`) come only from the request: the agent has no built-in idea of what is plausible for any object. Findings are capped by `max_result_findings`. It reports measurements and anomalies, not whether the motion is natural: no biomechanics, IK or retargeting is claimed.

## Scope
SGEO is authoritative for scene animation data and transactions. Spatial handles spatial queries. Simulation handles physical modeling. The facade refuses unsupported operations. UI integration is intentionally absent.

## Quickstart
Pass an SGEO Scene to `AnimationAgent.bind_scene(scene)`, then call `perform_task({"operation": "evaluate", "scene_id": scene.document_id, "payload": {"time": 0.5}})`. Write operations require the existing SGEO v1 track schema.

Caveat: scene bindings are process-local, not a persisted scene registry; deployment needs authorization and lifecycle integration. Direct scene mutation outside this facade can invalidate history. This is a foundation, **not** production-ready.
