"""Reproducible workloads for the agent, native-format and kernel improvements (one JSON object on stdout).

Usage:  PYTHONPATH=<checkout> python benchmarks/agents_intel/bench_core.py [section ...]
Sections: transforms, animation, simulation, spatial, reader, motion, simulation_reuse, communication.  Every figure is a median over repeated runs with the 95th
percentile next to it; workload sizes are part of the output so before/after files stay comparable.  A section that needs a
capability the checkout does not have reports ``"unavailable"`` instead of failing.
"""
from __future__ import annotations

import gc
import json
import platform
import random
import statistics
import sys
import time
import tracemalloc


def timed(function, repeats: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        function()
    gc.collect()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    return {"n": repeats, "median_ms": round(statistics.median(samples), 4),
            "p95_ms": round(samples[max(0, int(0.95 * len(samples)) - 1)], 4)}


def peak_mib(function) -> float:
    gc.collect()
    tracemalloc.start()
    function()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return round(peak / 2**20, 3)


def transforms() -> dict:
    from src.utils.spatial_formats.common.transforms import compose, require_transform, from_translation, from_axis_angle
    a = tuple(from_axis_angle((0, 0, 1), 0.3))
    b = tuple(from_translation(1, 2, 3))
    return {"workload": "1000 calls per sample",
            "require_transform": timed(lambda: [require_transform(a) for _ in range(1000)], 30),
            "compose": timed(lambda: [compose(a, b) for _ in range(1000)], 30)}


def _scene(chains: int, depth: int):
    from src.utils.spatial_formats.sgeo.scene import Scene
    from src.utils.spatial_formats.common.transforms import from_translation
    scene, tracks = Scene(), []
    for c in range(chains):
        parent = None
        for d in range(depth):
            oid = scene.add_object(name=f"o{c}_{d}", parent=parent, transform=from_translation(1, 0, 0))
            parent = oid
            tracks.append({"object_id": oid, "property": "translation", "interpolation": "linear",
                           "keyframes": [{"time": 0, "value": [0, 0, 0]}, {"time": 1, "value": [1, c * 0.01, d * 0.01]},
                                         {"time": 2, "value": [2, 0, 0]}]})
    scene.set_animation({"duration": 2, "tracks": tracks})
    return scene


def animation() -> dict:
    from src.utils.spatial_formats.sgeo.animation import evaluate_scene
    out = {}
    for chains, depth, repeats in ((20, 10, 15), (100, 20, 6)):
        scene = _scene(chains, depth)
        counter = iter(range(10**6))
        out[f"{chains * depth}_objects"] = timed(lambda: evaluate_scene(scene, (next(counter) % 20) * 0.1), repeats, 1)
        out[f"{chains * depth}_objects"]["peak_mib"] = peak_mib(lambda: evaluate_scene(scene, 0.5))
    return out


def simulation() -> dict:
    from src.agents.simulation_agent import SimulationAgent
    from src.agents.simulation.simulation_models import CallableSimulationModel

    def step(state, action, rng, dt, parameters, **_):
        v = state["v"] + (action - parameters.get("k", 1.0) * state["x"]) * dt + rng.normal(0, 0.01)
        return {"x": state["x"] + v * dt, "v": v}

    class Memory:
        def set(self, *a, **k): return True
        def publish(self, *a, **k): return True
        def get(self, *a, **k): return None

    model = CallableSimulationModel(step, model_id="oscillator", stochastic=True, thread_safe=True)
    agent = SimulationAgent(shared_memory=Memory(), agent_factory=None)

    def run(samples, steps):
        return agent.perform_task({"operation": "monte_carlo", "model": model, "options": {"samples": samples, "seed": 7},
                                   "simulation": {"initial_state": {"x": 1.0, "v": 0.0}, "actions": [0.0] * steps,
                                                  "parameters": {"k": 2.0}, "mode": "stochastic", "seed": 7, "time_step": 0.01}})

    out = {"workload": "monte carlo, 200 samples x 200 steps"}
    out["run"] = timed(lambda: run(200, 200), 5, 1)
    out["us_per_step"] = round(out["run"]["median_ms"] * 1000 / (200 * 200), 3)
    first = run(50, 50)
    out["deterministic_repeat"] = json.dumps(first.get("sample_seeds")) == json.dumps(run(50, 50).get("sample_seeds"))
    return out


def spatial() -> dict:
    import numpy as np
    out = {}
    from src.agents.spatial.world.geometry import Mesh, AABB
    from src.agents.spatial.world.collision import CollisionEngine
    from src.agents.spatial.spatial_index import SpatialIndex
    from src.agents.spatial.spatial_memory import SpatialMemory
    from src.agents.spatial.spatial_types import SpatialEntity

    def sphere_mesh(centre, rings, segments, radius=1.0):
        vertices, faces = [], []
        for r in range(rings + 1):
            phi = np.pi * r / rings
            for s in range(segments):
                theta = 2 * np.pi * s / segments
                vertices.append([centre[0] + radius * np.sin(phi) * np.cos(theta), centre[1] + radius * np.sin(phi) * np.sin(theta),
                                 centre[2] + radius * np.cos(phi)])
        for r in range(rings):
            for s in range(segments):
                a, b = r * segments + s, r * segments + (s + 1) % segments
                c, d = a + segments, b + segments
                faces += [(a, b, d), (a, d, c)]
        return Mesh(np.asarray(vertices), np.asarray(faces, dtype=int))

    engine = CollisionEngine()
    mesh_a, mesh_b = sphere_mesh((0, 0, 0), 24, 48), sphere_mesh((1.2, 0, 0), 24, 48)
    out["mesh_pair"] = {"triangles_each": len(list(mesh_a.triangles()))}
    out["mesh_pair"].update(timed(lambda: engine.test(mesh_a, mesh_b), 5, 1))
    result = engine.test(mesh_a, mesh_b)
    out["mesh_pair"]["collides"] = bool(result.collides)
    out["mesh_pair"]["broad_phase_only"] = bool(result.broad_phase_only)
    diagonal = sphere_mesh((1.5, 1.5, 0), 24, 48)  # bounding boxes overlap, the surfaces are 0.12 apart
    out["mesh_pair_bounds_overlap_no_contact"] = {"collides": bool(engine.test(mesh_a, diagonal).collides)}

    from src.agents.spatial.world.geometry import Sphere
    rng_np = np.random.default_rng(5)
    for count in (300, 2000):
        centres = rng_np.uniform(0, 60, size=(count, 3))
        spheres = {f"s{i}": Sphere(centres[i], 1.0) for i in range(count)}
        report = engine.pairs(spheres)
        out[f"collision_pairs_{count}_spheres"] = {**timed(lambda: engine.pairs(spheres), 5, 1), "colliding": report["colliding_count"], "candidates": report["candidate_pairs"]}
        if count == 300:      # what a caller had to do before: test every pair
            names = list(spheres)
            out["collision_all_pairs_loop_300_spheres"] = timed(lambda: [engine.test(spheres[a], spheres[b]) for i, a in enumerate(names) for b in names[i + 1:]], 3, 1)

    from src.agents.spatial.world.occupancy import OccupancyGrid2D
    from src.agents.spatial.world.planning import plan_grid_path_2d
    size = 256
    grid = OccupancyGrid2D(size, size)
    grid._log_odds[:] = -3.0
    blocked = rng_np.random((size, size)) < 0.25
    blocked[0, 0] = blocked[-1, -1] = False
    grid._log_odds[blocked] = 3.0
    plan = plan_grid_path_2d(grid, (0.5, 0.5), (size - 0.5, size - 0.5))
    out["path_plan_256x256_25pct_blocked"] = {**timed(lambda: plan_grid_path_2d(grid, (0.5, 0.5), (size - 0.5, size - 0.5)), 3, 1), "status": plan.status, "expansions": plan.expansions}

    rng = random.Random(3)
    for count in (500, 5000):
        memory = SpatialMemory()
        index = SpatialIndex(memory)
        for i in range(count):
            p = (rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100))
            index.insert(SpatialEntity(f"e{i}", p, bounds=None))
        index.nearest((50, 50, 50), k=3)
        moving = iter(range(10**6))

        def update_then_query():
            i = next(moving) % count
            index.insert(SpatialEntity(f"e{i}", (rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100))))
            index.nearest((50, 50, 50), k=3)

        out[f"update_then_nearest_{count}"] = timed(update_then_query, 12, 1)
    return out


def spatial_incremental() -> dict:
    """One moved entity then a k-nearest query: delta layer versus forcing a full rebuild every revision (same machine, same data)."""
    from src.agents.spatial.spatial_index import SpatialIndex
    from src.agents.spatial.spatial_memory import SpatialMemory
    from src.agents.spatial.spatial_types import SpatialEntity

    out = {}
    for count in (5000, 20000):
        for mode in ("incremental", "full_rebuild"):
            rng = random.Random(count)
            memory = SpatialMemory()
            index = SpatialIndex(memory)
            index.incremental = mode == "incremental"
            for i in range(count):
                memory.upsert_entity(SpatialEntity(f"e{i}", (rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100))))
            index.nearest((50, 50, 50), k=3)
            moving = iter(range(10**6))

            def update_then_query():
                i = next(moving) % count
                memory.upsert_entity(SpatialEntity(f"e{i}", (rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100))))
                index.nearest((50, 50, 50), k=3)

            out[f"{mode}_update_then_nearest_{count}"] = {**timed(update_then_query, 20 if mode == "incremental" else 8, 2),
                                                      "full_rebuilds": index.full_rebuilds, "incremental_updates": index.incremental_updates}
    return out


def reader() -> dict:
    """Parse, analysis and native-format reading on a generated 300-requirement specification (about 70 KB)."""
    import os
    import tempfile
    out = {}
    lines = ["# Subsystem Specification", ""]
    for section in range(1, 31):
        lines += [f"## {section} Requirements group {section}", ""]
        for item in range(10):
            lines.append(f"The unit {section}.{item} shall deliver at least {5 + item} L/min at {20 + section} \u00b0C and shall not exceed {30 + item} bar. See Section {max(1, section - 1)}.")
        lines.append("")
    text = "\n".join(lines)
    out["workload"] = {"requirements": 300, "bytes": len(text.encode())}
    from src.agents.reader.parser_engine import ParserEngine
    parser = ParserEngine()
    with tempfile.TemporaryDirectory() as folder:
        counter = iter(range(10**6))

        def cold():                                       # a new file every call, so the parse cache cannot answer
            path = os.path.join(folder, f"spec{next(counter)}.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text + f"\n<!-- {path} -->\n")
            return parser.parse(path)

        out["parse_cold"] = timed(cold, 15, 2)
        warm_path = os.path.join(folder, "warm.md")
        with open(warm_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        parser.parse(warm_path)
        out["parse_cache_hit"] = timed(lambda: parser.parse(warm_path), 30, 2)
        parsed = parser.parse(warm_path)
        try:
            from src.agents.reader.structure_engine import StructureEngine
            engine = StructureEngine()
            report = engine.analyze(parsed)
            out["analyze"] = {**timed(lambda: engine.analyze(parsed), 10, 1), "peak_mib": peak_mib(lambda: engine.analyze(parsed))}
            out["analyze"]["requirements_found"] = len(report.get("requirements", []))
        except ImportError as error:
            out["analyze"] = {"unavailable": f"capability absent: {error}"}
        try:
            from src.agents.reader.native_formats import NativeFormatReader
            from src.utils.sgeo import SGEODocument
            scene = SGEODocument.new("Bench", unit="m")
            for i in range(300):
                scene.add_box(width=1, depth=1, height=1, name=f"Box {i}", position=(i, 0, 0))
            path = os.path.join(folder, "scene.sgeo")
            scene.save(path)
            raw = open(path, "rb").read()
            native = NativeFormatReader()
            out["native_read_sgeo_300_objects"] = {**timed(lambda: native.read(".sgeo", raw, source=path), 10, 1), "bytes": len(raw)}
            out["native_identify_sgeo"] = timed(lambda: native.identify(raw), 30, 2)
        except ImportError as error:
            out["native_read_sgeo_300_objects"] = {"unavailable": f"capability absent: {error}"}
    return out


def reader_isolation() -> dict:
    """Cost of parsing in a worker process, and how fast a deadline really stops a long parse."""
    import tempfile
    import threading
    from pathlib import Path
    from src.agents.reader.isolation import live_workers, run_isolated_parse
    from src.agents.reader.parser_engine import ParserEngine
    from src.agents.reader.utils.reader_error import ReaderTimeoutError

    out = {}
    with tempfile.TemporaryDirectory() as directory:
        small = Path(directory) / "small.txt"
        small.write_text("alpha beta gamma\n" * 50, encoding="utf-8")
        engine = ParserEngine()
        out["small_file_in_process"] = timed(lambda: engine.parse(str(small)), 20, 2)
        out["small_file_isolated"] = timed(lambda: run_isolated_parse(small), 8, 1)
        big = Path(directory) / "big.txt"
        big.write_text("The unit shall weigh at most 5 kg and at least 2 kg.\n" * 600000, encoding="utf-8")
        started = time.perf_counter()
        engine.parse(str(big))
        full = time.perf_counter() - started
        budget = max(0.05, full / 4)
        out["big_file"] = {"bytes": big.stat().st_size, "parse_seconds_in_process": round(full, 3), "budget_seconds": round(budget, 3)}
        started = time.perf_counter()
        try:
            run_isolated_parse(big, deadline=time.monotonic() + budget, timeout_seconds=budget)
            outcome = "finished before the deadline"
        except ReaderTimeoutError:
            outcome = "killed at the deadline"
        out["big_file"]["isolated"] = {"outcome": outcome, "returned_after_seconds": round(time.perf_counter() - started, 3), "workers_left": len(live_workers())}
        # the in-process budget only stops waiting: the parse thread keeps running until it finishes
        finished = threading.Event()
        thread = threading.Thread(target=lambda: (engine.parse(str(big)), finished.set()))
        thread.start()
        thread.join(budget)
        out["big_file"]["in_process_thread_still_running_at_budget"] = thread.is_alive()
        thread.join()
    return out


def motion_generation() -> dict:
    """Waypoint joint-motion proposals for a 2-link arm: IK per waypoint (warm started), curve construction and verification."""
    from math import cos, pi, sin
    from src.utils.spatial_formats.common.ids import new_id
    from src.utils.spatial_formats.common.transforms import from_translation
    from src.utils.spatial_formats.sgeo.scene import Scene

    scene = Scene()
    root = scene.add_object(name="shoulder")
    elbow = scene.add_object(name="elbow", parent=root, transform=from_translation(1, 0, 0))
    tip = scene.add_object(name="tool", parent=elbow, transform=from_translation(1, 0, 0))
    joints = [{"id": new_id(), "object_id": oid, "kind": "revolute", "axis": [0, 0, 1], "lower": -pi, "upper": pi, "value": 0} for oid in (root, elbow)]
    scene.set_animation({"duration": 120, "tracks": [], "joints": joints}, version=2)
    out = {}
    for count in (1, 4, 12):
        waypoints = [{"time": 1.0 + i, "target": [1.2 * cos(0.3 + 0.1 * i), 1.2 * sin(0.3 + 0.1 * i), 0.0]} for i in range(count)]
        proposal = scene.generate_joint_path_motion(tip, waypoints, max_iterations=300, tolerance=1e-3)
        out[f"waypoints_{count}"] = {**timed(lambda: scene.generate_joint_path_motion(tip, waypoints, max_iterations=300, tolerance=1e-3), 3, 1),
                                    "status": proposal["status"], "max_waypoint_error": proposal.get("max_waypoint_error")}
    return out


def motion() -> dict:
    """Motion plausibility analysis over 100 objects x 600 samples (vectorised); absent before this work."""
    import numpy as np
    try:
        from src.agents.animations.motion_analysis import analyze_motion
    except ImportError as error:
        return {"unavailable": f"capability absent: {error}"}
    rng = np.random.default_rng(11)
    t = np.arange(600) * (1 / 60)
    objects, transforms_ = 100, np.zeros((600, 100, 16))
    transforms_[:, :, [0, 5, 10, 15]] = 1.0
    transforms_[:, :, 3:12:4] = np.cumsum(rng.normal(0, 0.02, size=(600, 100, 3)), axis=0)
    ids = [f"o{i}" for i in range(objects)]
    out = {"workload": "100 objects x 600 samples"}
    out["analyze_motion"] = {**timed(lambda: analyze_motion(t, ids, transforms_, limits={"max_speed": 5.0}), 10, 1),
                             "peak_mib": peak_mib(lambda: analyze_motion(t, ids, transforms_, limits={"max_speed": 5.0}))}
    return out


def simulation_reuse() -> dict:
    """A repeated, seeded, registered rollout: executed each time before this work, served from the opt-in cache after."""
    from src.agents.agent_factory import AgentFactory
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.simulation import CallableSimulationModel, SimulationRequest
    from src.agents.simulation_agent import SimulationAgent
    agent = SimulationAgent(SharedMemory(), AgentFactory())

    def transition(state, action, parameters, rng, dt):
        return state * (1.0 - parameters.get("rate", 0.1) * dt) + (action or 0)

    import numpy as np
    matrix = np.eye(32) + 0.01 * np.random.default_rng(1).standard_normal((32, 32))

    def implicit_step(state, action, parameters, rng, dt):          # one 32x32 linear solve per step: a model whose steps cost something
        return np.linalg.solve(matrix, state) * (1.0 - parameters.get("rate", 0.1) * dt) + (action or 0)

    agent.register_model(CallableSimulationModel(transition, model_id="decay", version="1"))
    agent.register_model(CallableSimulationModel(implicit_step, model_id="implicit", version="1"))

    def run(model_id, state, reuse):
        request = SimulationRequest(initial_state=state, actions=[0.0] * 2000, parameters={"rate": 0.1}, seed=7, time_step=0.01)
        return agent.simulate({"operation": "rollout", "simulation": request, "model_id": model_id, "options": {"reuse": reuse}})

    out = {"workload": "rollout, 2000 steps, seeded, repeated with identical inputs"}
    for label, model_id, state in (("scalar_model", "decay", 10.0), ("linear_solve_model", "implicit", np.ones(32))):
        out[f"{label}_executed_each_time"] = timed(lambda: run(model_id, state, False), 8, 1)
        try:
            run(model_id, state, True)
            out[f"{label}_served_from_cache"] = timed(lambda: run(model_id, state, True), 20, 1)
        except Exception as error:
            out[f"{label}_served_from_cache"] = {"unavailable": f"capability absent: {type(error).__name__}"}
    out["cache"] = agent.capabilities().get("result_reuse")
    return out


def communication() -> dict:
    """Building and validating one protected-channel message (payload checked and copied) at three payload sizes."""
    from src.communication.communication_types import new_message

    def payload(n):
        return {"items": [{"id": i, "text": "x" * 40, "vals": [1.5, 2.5, 3.5]} for i in range(n)]}

    out = {}
    for n in (5, 100, 400):
        body = payload(n)
        out[f"new_message_{len(json.dumps(body))}_bytes"] = timed(lambda: new_message("a", "b", "request", body, session_id="s1"), 300, 10)
    return out


SECTIONS = {"transforms": transforms, "animation": animation, "simulation": simulation, "spatial": spatial, "spatial_incremental": spatial_incremental, "reader": reader,
            "reader_isolation": reader_isolation, "motion": motion, "motion_generation": motion_generation, "simulation_reuse": simulation_reuse, "communication": communication}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SECTIONS)
    report = {"python": platform.python_version(), "machine": platform.machine(), "platform": platform.system()}
    for name in wanted:
        try:
            report[name] = SECTIONS[name]()
        except Exception as error:  # a section a checkout cannot run is reported, not hidden
            report[name] = {"unavailable": f"{type(error).__name__}: {error}"}
    json.dump(report, sys.stdout, indent=1, sort_keys=True)
    print()
