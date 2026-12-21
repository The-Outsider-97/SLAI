"""Reproducible workloads for the agent, native-format and kernel improvements (one JSON object on stdout).

Usage:  PYTHONPATH=<checkout> python benchmarks/agents_intel/bench_core.py [section ...]
Sections: transforms, animation, simulation, spatial, reader.  Every figure is a median over repeated runs with the 95th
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


def reader() -> dict:
    return {"unavailable": "measured by bench_reader.py"}


SECTIONS = {"transforms": transforms, "animation": animation, "simulation": simulation, "spatial": spatial, "reader": reader}

if __name__ == "__main__":
    wanted = sys.argv[1:] or [name for name in SECTIONS if name != "reader"]
    report = {"python": platform.python_version(), "machine": platform.machine(), "platform": platform.system()}
    for name in wanted:
        try:
            report[name] = SECTIONS[name]()
        except Exception as error:  # a section a checkout cannot run is reported, not hidden
            report[name] = {"unavailable": f"{type(error).__name__}: {error}"}
    json.dump(report, sys.stdout, indent=1, sort_keys=True)
    print()
