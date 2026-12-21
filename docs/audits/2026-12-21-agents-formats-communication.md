# Agents, native formats and communication — audit and enhancement (21 December 2026)

Scope: Animation, Spatial, Simulation and Reader agents; the SGEO, SDRW, SLDC and SPT formats and their processing code; the `communication/` subsystem.

**Base:** `SLAI-v.2.5` at `ffc6e109` (AGENTS.md names v2.5 as the target; it is 11 commits ahead of `main` at `8b14b871`). **Branch:** `claude/agents-formats-comm-20261221`. Commit-by-commit history is on the branch; whether it reached GitHub is stated in the delivery message, because that is only known after the final commit.

**Environment of every figure below:** one Linux VM, 4 cores, Python 3.12.16, numpy; `PYTHONHASHSEED` not fixed; medians with the 95th percentile in brackets; `SLAI_MODEL_SOURCE=local SLAI_MODEL_OFFLINE=1`. torch and playwright are **not installed** (torch cannot be installed here: the PyTorch wheel host is blocked and the PyPI build does not fit the disk), which is the cause of every collection error listed under Tests; scikit-learn, joblib and regex were installed for the second round. CI runs Python 3.10 for the compile job; `python3.10 -m compileall -q src benchmarks    # CI job; here: ast.parse on 3.10 of every changed file` passes.

## 1. Audit findings

| # | Class | Finding | Evidence | Status |
|---|---|---|---|---|
| 1 | P0 | `spt_pptx.py` used f-strings only Python 3.12 accepts; the 3.10 CI compile job fails | `ast.parse` under 3.10 | Fixed; guard test `tests/test_python_compatibility.py` (it caught one of my own later mistakes) |
| 2 | P0 | Mesh/mesh and mesh/box collision returned "collides" from bounding-box candidates (`broad_phase_only`), with wrong face indices; OBB distance was NaN or evaluated twice | benchmark: two spheres whose bounds overlap 0.12 apart reported colliding | Fixed: exact SAT narrow phase on an array BVH; exact distance |
| 3 | P1 | SGEO transform validation and composition dominated scene evaluation (4 validations per call) | profile | Fixed, bit-identical results |
| 4 | P1 | Simulation inspected the model callable's signature on every transition | profile | Fixed (read once) |
| 5 | P1 | Spatial had no all-pairs collision and no path query | API review | Added (`collision_pairs`, `path_plan`), no duplicate geometry kernel |
| 6 | P1 | k-d tree rebuilt with full sorts per revision | benchmark | Bucketed leaves and median selection (still a full rebuild; see limits) |
| 7 | P1 | Reader could not read SGEO/SDRW/SLDC/SPT; no structure, requirement, table or contradiction analysis; parse cache keyed by mtime (stale text if an edit kept the timestamp); no task timeout or cancel | code review | Added (section 3) |
| 8 | P1 | Animation had no plausibility or discontinuity analysis | API review | Added `analyze_motion` |
| 9 | P1 | Simulation recomputed identical seeded runs | benchmark | Opt-in result reuse |
| 10 | P1 | No conversion between 2D (SDRW) and 3D (SGEO) native formats | adapters review | Added with per-document loss report |
| 11 | P1 | Detection engine did not know the native formats (a `.sgeo` reported as a generic ZIP) and had no version negotiation | run | Added content-based identification |
| 12 | P2 | `communication_types.new_message` validated and copied the payload twice | benchmark | Fixed |
| 13 | P2 | Contradiction analysis was quadratic with unbounded candidate output (430 ms, 68 MiB for a 31 KB document of 300 near-identical requirements) | profile of my own first version | Capped and reported |

Not changed, with reasons, in section 7.

## 2. Plan and what was done

P0 first (items 1, 2), then P1 per component, then P2. Each change has tests and, where a number is claimed, a benchmark in `benchmarks/agents_intel/bench_core.py` (`before.json` is the base commit, `after.json` this branch, same machine, same session).

## 3. Implemented changes

**SGEO kernel** (`common/transforms.py`, `common/helpers.py`, `sgeo/scene.py`, `sgeo/animation.py`): faster `require_transform`/`compose`, `json_copy`, scene evaluation validates twice instead of four times. Results are bit-identical (tests compare against the old code path).

**Spatial** (`world/collision.py`, `world/planning.py`, `spatial_index.py`, `spatial_agent.py`): array BVH; separating-axis triangle test (17 axes); exact triangle/box distance; sweep-and-prune `aabb_overlap_pairs`; `CollisionEngine.test(..., exact=True)` is the default and `exact=False` keeps the old conservative behaviour; deterministic grid A* in 2D and 3D with expansion and deadline budgets and cancellation; new agent operations `collision_pairs` and `path_plan` (a geometric query on a supplied map; deciding where to go remains Planning's job, so `capabilities()["planning"]` stays false and `geometric_path_query` is true); config `max_collision_objects`, `max_path_expansions`, `path_deadline_seconds`.

**Simulation** (`simulation_helpers.py`, `simulation_memory.py`, `simulation_agent.py`): signature read once; strict fingerprint (`NotFingerprintable`, no `repr` fallback); `ResultReuseCache` (bounded LRU, pickle snapshots with a deep-copy fallback); `options.reuse` for registered models with a seed, no callables or timeout; reused results carry `metadata["reuse"]`. Results already separate the quantities of `SimulationResult.uncertainty` from the trajectory; the second round added the `information_states` block (section 3b).

**Animation** (`animations/motion_analysis.py`, `animation_agent.py`): `analyze_motion` as described in the Animation README. Limits come only from the request. Rigging and retargeting through the agent were not added.

**Reader** (`reader/native_formats.py`, `reader/structure_engine.py`, `parser_engine.py`, `detection_engine.py`, `reader_agent.py`, config): native reading through each format's own loader with stable block ids; `mode: analyze` (sections, tables with Min/Max column headers, requirements by modality, quantities with unit conversion, references, gaps, contradiction candidates, information states, provenance); content-hash parse-cache key; `timeout_seconds`, `default_timeout_seconds`, `cancel(run_id)`; native identification in `detect` (format, version, document id, `read_mode` = `native` / `upgrade_in_memory` / `refused`, required features); candidate and pair-check budgets reported in `limits`.

**Formats** (`adapters/slai_dimension.py`): `drawing_to_scene` and `scene_to_drawing` with a `ConversionReport` computed from the actual document (preserved ids in `object_mapping`, `dropped`, `approximations`, `assumptions`), the usual `policy` enforcement (`strict` refuses before building), unit conversion and `slai.source_*` provenance metadata. A projection is reported as class `projection` because depth cannot be recovered. This is a declared mapping between two formats, not a shared schema. The second round extended what it converts (section 3b).

**Communication** (`communication_types.py`): payload checked and copied once per message. See the architectural decision below for what was deliberately not added.

## 3b. Second round: the five limitations of the first report

1. **Spatial index, incremental** (`world`-independent: `spatial_memory.py`, `spatial_index.py`). `SpatialMemory` now keeps an insertion rank per entity and a bounded change log (`entity_changes_since`). `SpatialIndex` keeps its k-d tree and overlays the changes since that revision (a delta layer plus dead sets) and compacts when the overlay passes a fraction of the tree (`compaction_floor` 32, `compaction_fraction` 0.1, `incremental_min_entities` 64, switch `incremental`). Results equal a fresh rebuild, ties included (randomised edit sequences with frames and integer-grid ties are compared against a fresh index in `tests/agents/test_spatial_index_incremental.py`). Measured, one update plus a k-nearest query: 5,000 entities 5.11 ms rebuild vs 0.36 ms incremental; 20,000 entities 25.8 ms vs 0.48 ms.
2. **Reader hard timeout** (`reader/isolation.py`, `reader_agent.py`). Opt-in `isolate_parsers` (and `ReaderAgentTask.isolate`) parses in a separate process in its own session; the deadline or `cancel()` kills the whole process group. The result comes back as JSON through a private temporary file, never pickle, because the worker has just read an untrusted document; the Reader's error classes and fields are rebuilt. `isolation_memory_limit_mb` applies RLIMIT_AS on POSIX. A worker that dies is reported as `ParseFailureError`. Cost: process start, 141.7 ms for a small file versus 0.138 ms in-process, which is why it is off by default. Measured on a 31.8 MB file: in-process 2.423 s; with a 0.606 s budget the isolated run returned at 0.634 s with the worker killed and no workers left, while the in-process thread was still running at the budget. A mid-pipeline timeout used to surface as `READER_CANCELLED`; it is now `READER_TIMEOUT`.
3. **Simulation information states** (`simulation/information_states.py`). `perform_task` adds `information_states` (switch: `options.information_states=false`, config `include_information_states`): inputs are *stated* (what the request set) or *assumed* (library defaults read from the dataclass, the engine-generated seed, a horizon taken from the number of actions, model constants); outputs are *calculated* (a single run, one realisation for its seed, scenarios, counterfactuals with a causal caveat) or *estimated* (Monte Carlo summaries and convergence, sensitivity, distribution analyses, with sample count and standard error). `simulate()` return objects are unchanged.
4. **Animation motion generation** (`sgeo/kinematics.py`, `sgeo/scene.py`, `animation_agent.py`). The first report's "no IK" was too broad: forward and inverse kinematics and a single-goal `generate_joint_motion` already existed in SGEO; the agent did not expose generation. Added: `monotone_tangents` (shape-preserving, no overshoot), an IK warm start, `Scene.generate_joint_path_motion` (timed waypoints, each solved from the previous pose, cubic joint tracks that never leave the range of the two keys they join, every waypoint verified by evaluating the proposed animation, nothing written), and the agent operation `generate_joint_motion` (a proposal with `committed: false`, committed through `set_animation_v2` with `expected_revision`). The adapter-bound agent could not commit v2 animation (the check demanded a native `Scene`); the adapter now declares `supports_animation_v2` and validates through the scene. Measured on a 2-link arm: 1 / 4 / 12 waypoints 16.2 / 63.3 / 183.8 ms, worst waypoint error 1.8e-6 / 3.9e-5 / 3.9e-5. Scope: position of one end effector within joint limits on a scene without authored tracks, drivers or constraints; not collision-free, not dynamic, not optimal between waypoints.
5. **2D/3D conversion** (`adapters/slai_dimension.py`). Splines lift as the *same* NURBS curve; ellipses as their exact rational quadratic NURBS; text and dimensions as annotation nodes whose metadata holds the whole entity (no 3D geometry, so a 3D viewer does not draw them, which the report states as an approximation and which `strict` refuses). Projection: a non-rational NURBS curve gives the exact 2D spline of its projected control points (the projection is affine); the ellipse form comes back as an exact ellipse, also when tilted; other rational curves are sampled adaptively to `curve_tolerance`, with the worst deviation measured at three points per chord reported (a test, not a proof; an independent dense check in the tests stays within twice the tolerance); NURBS surfaces and B-reps are outlined by the convex hull of their tessellation (reported). In the plan view annotation nodes come back as the original text and dimension entities, shifted by any translation they received in 3D; elsewhere, or under a rotated or scaled parent, they are reported as dropped. Hatches and block inserts remain dropped. New tests: 18 in `tests/spatial_formats/test_slai_dimension_curves_annotations.py`; five older tests were updated because they asserted that text, splines and NURBS are dropped.

## 4. Benchmarks (median ms, p95 in brackets; before = base commit, after = this branch)

| Item | Before | After |
|---|---|---|
| `compose()` x1000 | 21.22 (24.82) | 4.657 (5.216) |
| `require_transform()` x1000 | 4.437 (5.402) | 0.9335 (1.16) |
| `evaluate_scene`, 200 objects | 37.14 (40.13) | 11.1 (12.33) |
| `evaluate_scene`, 2000 objects (peak 9.97 → 7.45 MiB) | 395.6 (397.1) | 121.5 (124.8) |
| Monte Carlo 200 samples x 200 steps | 946.9 (957.1) | 473.8 (477.9) |
| Mesh pair, 2208 triangles each | 322.7 (324) — and a wrong answer | 28.71 (30.16) — exact |
| k-d update + nearest, 500 entities | 1.605 (1.902) | 0.2841 (0.4305) |
| k-d update + nearest, 5000 entities | 16.36 (20.19) | 2.663 (3.104) |
| `new_message`, 0.45 KB / 8.9 KB / 35.9 KB payload | 0.0278 / 0.333 / 1.353 | 0.0193 / 0.1726 / 0.669 |
| Repeat identical seeded rollout, 2000 steps, scalar model | 55.11 (72.1) | 5.111 (6.133) |
| same, 32x32 linear solve per step | 106.1 (124.6) | 8.789 (26.61) |
| Reader parse of a 31 KB markdown file, cold / cache hit | 2.402 / 2.289 | 2.461 / 2.513 (**no change; none claimed**) |

Capabilities that did not exist before, so there is no "before": all-pairs collision of 300 spheres 2.68 ms versus 131 ms for looping the pairwise test (2000 spheres: 27.1 ms); grid path on 256x256 with 25 % blocked cells 237.7 ms (20,599 expansions); `analyze_motion` 100 objects x 600 samples 34.7 ms (peak 20.9 MiB); Reader structure analysis of 300 requirements 44.1 ms (peak 5.1 MiB; my first version took 430 ms and 68 MiB because candidate output was unbounded — it is now capped at `max_candidates`, which changes what is returned for pathological, highly repetitive documents and says so in `limits`); native read of a 300-object SGEO 67.3 ms; native identification 0.089 ms.

The Monte Carlo and part of the rollout gain come from the signature fix, the rest of the reuse gain from the cache. The reuse hit cost is dominated by copying the 2000-step trajectory, so a very cheap model gains little (18.8 ms executed versus 5.1 ms reused on this machine).

Second-round figures (same machine, one session; sections `spatial_incremental`, `reader_isolation`, `motion_generation` of the same script) are quoted in section 3b. No speed-up is claimed for Reader isolation (it is slower per file; its value is the guaranteed stop) or for motion generation (new capability).

Reproduce: `PYTHONPATH=<checkout> python benchmarks/agents_intel/bench_core.py [section ...]`.

## 5. Tests (exact results; same machine; base commands run on a clean worktree of `ffc6e109`; second round after installing scikit-learn, joblib and regex)

| Suite | Base | This branch (final) |
|---|---|---|
| `tests/agents` (`-n 4`, collection errors continued) | 762 passed, 3 failed, 13 skipped, 12 errors | 888 passed, 1 failed, 13 skipped, 12 errors |
| `tests/test_*.py` (top level, includes SLDC and Reader) | 728 passed, 6 failed, 25 skipped, 4 errors | 803 passed, 6 failed, 26 skipped, 4 errors (same failing set) |
| `tests/presentation_formats` | 601 passed, 14 failed, 64 skipped, 1 error | identical |
| `tests/spatial_formats` + `tests/test_sldc*.py` | not run as one set on the base | 997 passed, 24 skipped |
| Communication (`tests/test_communication_*.py`) | 169 passed, 3 skipped | 172 passed, 3 skipped |
| `compliance`, `domain_models`, `knowledge_assurance*`, `learning`, `scraper` | 880 passed, 4 failed | identical (880 passed, 4 failed) |
| `tests/test_python_compatibility.py` | file absent on the base | 9 passed, 1 skipped |

Python 3.10: every one of the 54 changed `.py` files parses on 3.10 (checked with `ast.parse`, no bytecode written).

**Failures and errors, all present on the base:** the 12 `tests/agents` collection errors and the 4 top-level import errors need torch (the base shows the same 12 and 4). The one `tests/agents` failure, `test_experimentation_ensembles::PseudoreplicationEnsemble`, passes on its own (14 passed) and fails in the parallel run on the base too (the base also fails two `test_experimentation_statistics` tests that pass on the branch once scikit-learn is installed; I did not establish why); it depends on worker distribution. The 4 `learning/test_memory_checkpoint` failures happen only when another test module leaves a stand-in `torch` entry in `sys.modules`; run alone the module cannot import torch. The presentation failures are a missing built SPT client (`applications/spt/dist`), `applications.spt.app`, playwright, and `test_markdown_outline_keeps_every_sentence` (fails identically on the base; not investigated). The 6 top-level failures are LANTRA and `train_slailm` tests that need torch.

**Applications.** Tested through an overlay of the desktop checkout with this branch's `src/utils/spatial_formats` (the files I changed in that package are identical to the desktop's at the base) against a control using the desktop's own files:

| App | Treatment | Control |
|---|---|---|
| SPADRA, 78 of 167 test files (the first 56 alphabetically, plus 22 more that touch transforms or animation) | 1574 passed; 14 failed (`test_commits` 11, `test_bundle` 3) | the same 14 fail in the control (`test_commits` and `test_bundle` re-run) |
| SPT (`applications/spt/tests`) and Reader app | 453 passed, 31 failed | the same 31 fail in the control |
| SLAI Writer | 578 passed; 38 failed; 9 errors | same counts and same failing sets |

Not run: 89 of the 167 SPADRA test files (time), the TypeScript suites, and SEngine as a named application (no such application exists in this repository; `src/agents/stem` and `learning/slaienv.py` mention it and their tests are in `tests/agents`). The control failures were not investigated beyond showing they are not caused by this branch.

## 6. Architectural decisions

* **Communication is not a router.** `src/communication` is a protected, encrypted, hash-chained audit channel; its README says it is not an agent or router. Routing, capability negotiation and deadlines already exist in `agents/collaborative` and `agents/runtime_contracts.py`. Adding routing, backpressure or typed task contracts there would duplicate them and could bypass Governance, so only a validation-cost fix was made. No governance behaviour changed.
* **No shared 2D/3D schema.** Conversion is an explicit, reported mapping; unsupported content is listed rather than approximated silently.
* **Reader never trusts file names.** The package's media type and its own loader decide the format.
* **Rule-based analysis labelled as such.** Contradiction candidates are leads with sources and a stated method, never verdicts; the report lists what is not done (coreference, negation beyond modal verbs, decimal commas, OCR).
* **Opt-in reuse.** Simulation reuse needs `options.reuse`, a registered model, and a seed; anything not provably identical is a miss.
* **Spatial planning stays out of Spatial.** `path_plan` answers whether a free path exists on a supplied grid.

## 7. Limitations and not done

* **Spatial index:** the incremental path needs the change log to reach back to the index's revision (default 8,192 changes) and at least `incremental_min_entities` entities; otherwise it rebuilds, which is correct but slower. Queries merge the delta with the tree, so a very large pending delta costs more until compaction.
* **Reader isolation is opt-in** and costs a process start per parse (about 140 ms). Memory limiting uses RLIMIT_AS and exists on POSIX only; on Windows the deadline and cancel kill the worker process itself (helpers it spawned are not killed as a group) and no memory cap applies; I could not test Windows here. Without `isolate_parsers`, timeouts remain cooperative: a library call already running in a thread cannot be interrupted.
* **Simulation `information_states`** classifies what the request, the library and the run provide. It does not judge whether a model is valid for the question.
* **Animation motion generation** covers position of one end effector within joint limits on a scene without authored tracks, drivers or constraints. It is not collision-free, not dynamic and not optimal between waypoints; there is no rigging, blending, retargeting through the agent or incremental evaluation cache. `analyze_motion` measures; it does not judge naturalness.
* **2D/3D:** text and dimensions are carried but not drawn in 3D; hatches and block inserts are dropped; a rational curve other than the ellipse form is a sampled polyline in 2D; NURBS surface, B-rep and mesh outlines are convex hulls (concavities and holes are lost); there is no hidden-line removal; annotation restoration works in the plan view only. Dimension suffix and override text are not rescaled when the unit changes (reported).
* Contradiction candidates are capped (`max_candidates`, default 2000), so in a very repetitive document later candidates are not reported.
* The parse cache change is a correctness fix. No speed-up is claimed.
* `data/governance/*.db` and `data/provenance/provenance_store.json` are rewritten by the test suite; they were reverted and are not part of any commit.
* Not verifiable here: anything needing torch (LANTRA, training, perception and safety models), playwright, or the built SPT client; GitHub Actions has not run these tests. The applications run (section 5) was done in the first round and not repeated.

## 8. Commands

```
python -m pytest -q -p no:cacheprovider -n 4 tests/agents tests/test_python_compatibility.py --continue-on-collection-errors
python -m pytest -q -p no:cacheprovider -n 4 tests/spatial_formats tests/test_sldc*.py
python -m pytest -q -p no:cacheprovider -n 4 tests/presentation_formats tests/test_sldc*.py
python -m pytest -q -p no:cacheprovider -n 4 tests/test_communication_*.py
python -m pytest -q -p no:cacheprovider tests/test_reader_native_structure.py tests/test_reader_native_identification.py tests/test_reader_engines.py tests/test_reader_hardening.py
python -m pytest -q -p no:cacheprovider tests/spatial_formats/test_slai_dimension.py tests/spatial_formats/test_slai_dimension_curves_annotations.py tests/spatial_formats/test_sgeo_joint_path_motion.py tests/agents/test_spatial_*.py tests/agents/test_simulation_*.py tests/agents/animations tests/test_reader_isolation.py
python3.10 -m compileall -q src benchmarks    # CI job; here: ast.parse on 3.10 of every changed file
```
