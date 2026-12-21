# SLAI Animation — initial integration foundation

This first implementation reuses SGEO's validated `slai.animation.v1` tracks and read-only scene evaluation. It does **not** claim full native animation, IK, rigging, retargeting, choreography, or learned motion. Those are deferred until validated and implemented.

Implemented: typed request, read-only evaluation, revision-checked edits to SGEO animation, simple bounded edit metadata, timebase/interpolation/playback utilities, config binding, BaseAgent facade, and `analyze_motion` (below).

### Motion analysis (`operation: analyze_motion`)
Samples the scene's evaluated world transforms (`times`, or `start`/`end`/`step`, or `start_frame`/`end_frame` with optional `fps`) and measures what actually moves: speed, acceleration and angular speed by finite differences on the real, possibly non-uniform, time grid, a per-object summary (path length, peaks with the time they occur), and findings: `position_discontinuity`, `rotation_discontinuity`, `handedness_flip`, `degenerate_scale`, `limit_violation`. A jump is a change many times larger than the object's own neighbourhood, so a step-interpolated track that jumps *by declaration* is reported as `declared_by_track` instead of as a fault. Limits (`max_speed`, `max_acceleration`, `max_angular_speed`) come only from the request: the agent has no built-in idea of what is plausible for any object. Findings are capped by `max_result_findings`. It reports measurements and anomalies, not whether the motion is natural: no biomechanics, IK or retargeting is claimed.

## Scope
SGEO is authoritative for scene animation data and transactions. Spatial handles spatial queries. Simulation handles physical modeling. The facade refuses unsupported operations. UI integration is intentionally absent.

## Quickstart
Pass an SGEO Scene to `AnimationAgent.bind_scene(scene)`, then call `perform_task({"operation": "evaluate", "scene_id": scene.document_id, "payload": {"time": 0.5}})`. Write operations require the existing SGEO v1 track schema.

Caveat: scene bindings are process-local, not a persisted scene registry; deployment needs authorization and lifecycle integration. Direct scene mutation outside this facade can invalidate history. This is a foundation, **not** production-ready.
