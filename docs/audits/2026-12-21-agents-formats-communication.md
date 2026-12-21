# Agents, native formats and communication — audit and enhancement (21 December 2026)

Scope: Animation, Spatial, Simulation and Reader agents; the SGEO, SDRW, SLDC and SPT formats and their processing code; the `communication/` subsystem.

**Base:** `SLAI-v.2.5` at `ffc6e109` (AGENTS.md names v2.5 as the target; it is 11 commits ahead of `main` at `8b14b871`). **Branch:** `claude/agents-formats-comm-20261221`. Nothing was pushed (the sandbox blocks GitHub pushes); the branch is local.

**Environment of every figure below:** one Linux VM, 4 cores, Python 3.12.16, numpy; `PYTHONHASHSEED` not fixed; medians with the 95th percentile in brackets; `SLAI_MODEL_SOURCE=local SLAI_MODEL_OFFLINE=1`. torch, sklearn, joblib, regex and playwright are **not installed**, which is the cause of every collection error listed under Tests. CI runs Python 3.10 for the compile job; `python3.10 -m compileall -q src benchmarks` passes.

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

**Simulation** (`simulation_helpers.py`, `simulation_memory.py`, `simulation_agent.py`): signature read once; strict fingerprint (`NotFingerprintable`, no `repr` fallback); `ResultReuseCache` (bounded LRU, pickle snapshots with a deep-copy fallback); `options.reuse` for registered models with a seed, no callables or timeout; reused results carry `metadata["reuse"]`. Results already separate the quantities of `SimulationResult.uncertainty` from the trajectory; this work did **not** add a new split of calculated / assumed / estimated outcomes (section 7).

**Animation** (`animations/motion_analysis.py`, `animation_agent.py`): `analyze_motion` as described in the Animation README. Limits come only from the request. No IK, rigging or retargeting was added.

**Reader** (`reader/native_formats.py`, `reader/structure_engine.py`, `parser_engine.py`, `detection_engine.py`, `reader_agent.py`, config): native reading through each format's own loader with stable block ids; `mode: analyze` (sections, tables with Min/Max column headers, requirements by modality, quantities with unit conversion, references, gaps, contradiction candidates, information states, provenance); content-hash parse-cache key; `timeout_seconds`, `default_timeout_seconds`, `cancel(run_id)`; native identification in `detect` (format, version, document id, `read_mode` = `native` / `upgrade_in_memory` / `refused`, required features); candidate and pair-check budgets reported in `limits`.

**Formats** (`adapters/slai_dimension.py`): `drawing_to_scene` and `scene_to_drawing` with a `ConversionReport` computed from the actual document (preserved ids in `object_mapping`, `dropped`, `approximations`, `assumptions`), the usual `policy` enforcement (`strict` refuses before building), unit conversion and `slai.source_*` provenance metadata. A projection is reported as class `projection` because depth cannot be recovered. This is a declared mapping between two formats, not a shared schema.

**Communication** (`communication_types.py`): payload checked and copied once per message. See the architectural decision below for what was deliberately not added.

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

Reproduce: `PYTHONPATH=<checkout> python benchmarks/agents_intel/bench_core.py [section ...]`.

## 5. Tests (exact results; same machine; base commands run on a clean worktree of `ffc6e109`)

| Suite | Base | This branch |
|---|---|---|
| `tests/agents` (`-n 4`, collection errors continued) | 722 passed, 1 failed, 13 skipped, 16 errors | 830 passed, 4 failed, 14 skipped, 16 errors |
| `tests/test_*.py` (top level, excluding SLDC) | 728 passed, 6 failed, 4 errors | 788 passed, same 6 failed, same 4 errors |
| `tests/presentation_formats`, `tests/test_sldc*` | 795 passed, 14 failed, 71 skipped, 1 error | identical |
| `tests/spatial_formats`, `test_sldc*`, `test_face_modifiers` | 737 passed, 17 skipped (spatial_formats alone) | 971 passed, 24 skipped (includes SLDC and 17 new adapter tests) |
| Communication (11 modules) | 169 passed, 3 skipped | 172 passed, 3 skipped |
| `compliance`, `domain_models`, `knowledge_assurance*`, `learning`, `scraper` | 880 passed, 4 failed | identical |
| Reader (`test_reader_*`) | 63 | 111 passed |

**Failures and errors, all present on the base:** the 16 `tests/agents` collection errors and the 4 top-level import errors are missing torch / sklearn / joblib / regex. The `tests/agents` failures are `test_evaluation_test_generator` (sklearn) and three `test_experimentation_*` tests that pass alone but fail when a worker has loaded a module that leaves a non-class `torch` entry; the same three fail on the base with `-n 3`, so they depend on worker distribution. The presentation failures are a missing built SPT client (`applications/spt/dist`), `applications.spt.app`, playwright, and one `test_markdown_outline_keeps_every_sentence` failure I did not investigate. The 6 top-level failures are LANTRA and `train_slailm` tests that need torch.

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

* The spatial index still rebuilds per entity revision (cheaper now). `SpatialMemory` keeps no change log, so an incremental overlay would need a memory change that I did not make.
* Reader timeouts are cooperative: a library call already running in a worker thread cannot be interrupted.
* No new separation of calculated, assumed, estimated and uncertain outcomes was added to Simulation results.
* The adapters do not convert splines, ellipses, text, dimensions, hatches, NURBS or B-reps between 2D and 3D; they report them as dropped. Mesh outlines in projection are convex hulls.
* No IK, constraints solver, blending or incremental evaluation cache was added to Animation; `analyze_motion` measures, it does not generate motion.
* Contradiction candidates are capped (`max_candidates`, default 2000), so in a very repetitive document later candidates are not reported.
* The parse cache change is a correctness fix. No speed-up is claimed.
* `data/governance/*.db` and `data/provenance/provenance_store.json` are rewritten by the test suite; they were reverted and are not part of any commit.
* The sandbox has no GitHub access; GitHub Actions has never run these tests.

## 8. Commands

```
python -m pytest -q -p no:cacheprovider -n 4 tests/agents tests/test_python_compatibility.py --continue-on-collection-errors
python -m pytest -q -p no:cacheprovider -n 4 tests/spatial_formats tests/test_sldc*.py
python -m pytest -q -p no:cacheprovider -n 4 tests/presentation_formats tests/test_sldc*.py
python -m pytest -q -p no:cacheprovider -n 4 tests/test_communication_*.py
python -m pytest -q -p no:cacheprovider tests/test_reader_native_structure.py tests/test_reader_native_identification.py tests/test_reader_engines.py tests/test_reader_hardening.py
python -m pytest -q -p no:cacheprovider tests/spatial_formats/test_slai_dimension.py tests/agents/test_spatial_*.py tests/agents/test_simulation_*.py tests/agents/animations
python3.10 -m compileall -q src benchmarks
```
