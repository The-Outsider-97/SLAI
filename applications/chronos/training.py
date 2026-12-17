"""Headless batches using the live Match, SlaiBrain and SLAI external learner.

Run outside the interactive server. No training algorithm or alternate rules live here.
Each decision has a seed derived from (batch seed, game, turn, seat). The game store
binds cached results and explicit resume cursors to immutable experiment identities.
A resumed learner credits only decisions made after restart.

Evaluation scope is declared, not implied (``BatchConfig.opponent_adaptation``): ``frozen`` evaluates the whole agent (policy *and* opponent models) without any
update, ``session`` lets the opponent models adapt in memory from an empty start, never saved, and ``persist`` (training only) saves what they learn. Every
mode keeps its opponent models in its own directory (``<data-dir>/<namespace>/<mode>``), so evaluations cannot influence each other or a training run.
Scores come with intervals over matched *clusters* (the two games of a pair), see ``stats``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import platform
import re
import sys
import time
import tracemalloc
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..tools import slai
from . import rules as R
from . import stats
from .brain import BrainConfig, ModelBook, SlaiBrain
from .bridge import SlaiBridge
from .knowledge import TacticStore, load_library
from .learner import ChronosLearner, schema_fingerprint
from .match import Match
from .npc import Npc
from .opponent import OpponentModel
from .seeds import decision_seed                      # noqa: F401  (re-exported: the benchmark runner imports it from here)
from .store import Store


@dataclass(frozen=True)
class BatchConfig:
    games: int = 24
    seed: int = 20261206
    sizes: tuple[int, ...] = (9, 11, 13)
    opponents: tuple[str, ...] = ('rookie', 'regular', 'veteran', 'self')
    mode: str = 'evaluate'
    samples: int = 12
    per_style: int = 3
    think_ms: int = 1000
    max_turns: int = 40
    curriculum: bool = False
    memory_policy: bool = False
    namespace: str = 'default'
    checkpoint_version: str | None = None
    resume_run_id: str | None = None
    opponent_adaptation: str | None = None       # None: train -> persist, otherwise frozen. See the module text
    moves_per_turn: int = 5
    tactical_delays: bool = False
    max_delays: int = 1
    formations: tuple[str, ...] = ("classic",)
    custom_slots: tuple[int, ...] | None = None
    armies: tuple[int | str, ...] = (R.CLASSIC_SCOUTS,)       # per seat: Scouts (2..7), 'scouts/cavalry' (e.g. '6/2'), or 'adaptive': SLAI picks army and formation together from its own results
    cavalry: bool = False                                     # the match lets a side field Cavalry (13x13 and 15x15 only)

    def adaptation(self) -> str:
        return self.opponent_adaptation or ('persist' if self.mode == 'train' else 'frozen')

    def brain_learning(self) -> str:
        return {'frozen': 'off', 'session': 'session', 'persist': 'persist'}[self.adaptation()]

    def validate(self) -> None:
        if self.games < 1 or self.mode not in ('off', 'evaluate', 'train'):
            raise ValueError('games must be positive; mode is off, evaluate or train')
        if not self.sizes or any(s not in R.SIZES for s in self.sizes):
            raise ValueError('board sizes must be 9, 11, 13 or 15')
        if not self.opponents or any(o not in ('rookie', 'regular', 'veteran', 'self') for o in self.opponents):
            raise ValueError('opponents are rookie, regular, veteran or self')
        if self.samples < 1 or self.per_style < 1 or self.think_ms < 1:
            raise ValueError('search budgets must be positive')
        R.Rules(max_turns=self.max_turns, moves_per_turn=self.moves_per_turn, tactical_delays=self.tactical_delays, max_delays=self.max_delays).validate_new_match()
        if self.cavalry and any(s not in R.CAVALRY_SIZES for s in self.sizes):
            raise ValueError('Cavalry is available on 13x13 and 15x15 only: remove the other board sizes or the Cavalry option')
        if not self.formations or any(f not in (*R.FORMATION_NAMES, 'adaptive') for f in self.formations):
            raise ValueError('formations must name predefined, custom or adaptive deployments')
        if not self.armies:
            raise ValueError('name at least one army')
        try:
            for a in self.armies:
                if a != 'adaptive':
                    for size in self.sizes:
                        R.validate_army(R.Rules(size=size, cavalry=self.cavalry), parse_army(a))
        except R.RuleError as exc:
            raise ValueError(f'armies are Scouts (2-7), scouts/cavalry (0-2 Cavalry, only when Cavalry is enabled) or adaptive: {exc.message}') from exc
        capacities = {R.army_capacity(s) for s in self.sizes}
        if 'custom' in self.formations and (self.custom_slots is None or len(capacities) != 1 or len(self.custom_slots) != next(iter(capacities))
                                            or any(type(c) is not int for c in self.custom_slots) or set(self.custom_slots) != set(range(len(self.custom_slots)))):
            raise ValueError('custom formations require a permutation of the home-rank slots, and every board size of the run must have that many (9, 11, 13 or 30)')
        if self.adaptation() not in ('frozen', 'session', 'persist') or (self.mode != 'train' and self.adaptation() == 'persist'):
            raise ValueError('opponent_adaptation is frozen or session; persist is for training only (an evaluation never writes opponent models)')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', self.namespace) or '..' in self.namespace:
            raise ValueError('namespace must be 1-64 letters, digits, dots, dashes or underscores (it names a directory)')
        if self.resume_run_id is not None and (not isinstance(self.resume_run_id, str) or len(self.resume_run_id) != 64
                                               or any(c not in '0123456789abcdef' for c in self.resume_run_id)):
            raise ValueError('resume_run_id must be the full 64-character batch run ID')


BATCH_SCHEMA = 'chronos.batch.v4'


def parse_army(value: Any) -> R.Army:
    """An army from the command line or a config: a number of Scouts, or 'scouts/cavalry'."""
    if isinstance(value, str) and '/' in value:
        scouts, cavalry = value.split('/', 1)
        return (int(scouts), int(cavalry))
    return R.as_army(int(value) if isinstance(value, str) else value)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _code_identity() -> dict[str, Any]:
    """Content identity works with dirty checkouts and installed source, without trusting a branch name."""
    sources = {f'chronos/{p.name}': p for p in Path(__file__).parent.glob('*.py')}
    root = slai.find_slai_root()
    shared = ('contracts.py', 'external_dispatch.py', 'external_learning.py', 'softmax_policy.py', 'transition_store.py')
    if root is not None:
        for name in shared:
            loaded = sys.modules.get(f'src.agents.learning.{name[:-3]}')
            sources[f'slai/learning/{name}'] = Path(loaded.__file__) if loaded is not None else root/'src/agents/learning'/name
        sources.update({f'slai/checkpointing/{p.name}': p for p in (root/'checkpointing').glob('*.py')})
        assurance = root/'src/agents/knowledge/assurance'
        sources.update({f'slai/knowledge/{p.relative_to(assurance).as_posix()}': p for p in assurance.rglob('*.py')})
        sources.update({f'slai/tools/{name}': root/'applications/tools'/name for name in ('database.py', 'slai.py')})
    hashes = {}
    for label, path in sorted(sources.items()):
        try:
            hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f'Cannot verify experiment source {label}: {exc}') from exc
    from . import search
    return {'sources': hashes, 'python': platform.python_version(), 'system': platform.system(),
            'numpy': getattr(search.np, '__version__', None)}


def _agent_state(brain: SlaiBrain, config: BatchConfig) -> dict[str, Any]:
    """Full decision-relevant policy and opponent state; no truncated display hashes."""
    policy = None
    service = brain.learner.services.get('chronos.style')
    if service is not None:
        if not hasattr(service.policy, 'behavior_fingerprint'):
            raise ValueError('Update SLAI: this runner requires behavior-policy fingerprint support')
        metadata = service.metadata().to_dict()
        policy = {k: metadata[k] for k in ('algorithm', 'schema_version', 'parameter_hash', 'state_hash',
                  'hyperparameter_hash', 'training_step', 'consumed_episodes', 'consumed_transitions',
                  'checkpoint_id', 'action_dim', 'feature_dim', 'mode', 'learning_enabled')}
        policy['schema_fingerprint'] = service.config.schema_fingerprint
        policy['behavior_fingerprint'] = service.policy.behavior_fingerprint
        policy['random_state'] = copy.deepcopy(service.policy._rng.bit_generator.state)
        policy['service_config'] = asdict(service.config)
        policy['service_config']['checkpoint_dir'] = bool(service.config.checkpoint_dir)
    keys = {'slai' if name == 'self' else f'npc:{name}' for name in config.opponents}
    opponents = {key: copy.deepcopy(vars(brain.book.get(key))) for key in sorted(keys)}
    state = {'mode': brain.learner.mode, 'policy': policy, 'opponents': opponents}
    return json.loads(json.dumps(state, allow_nan=False))


def _save_run(store: Store, run_id: str, run: dict[str, Any]) -> None:
    run['reportHash'] = _digest(run['report']) if run.get('report') is not None else None
    store.db.execute('INSERT OR REPLACE INTO meta (key,value) VALUES (?,?)',
                     (f'batch:{run_id}', json.dumps(run, sort_keys=True, allow_nan=False)))


def _load_run(store: Store, run_id: str) -> dict[str, Any] | None:
    row = store.db.row('SELECT value FROM meta WHERE key = ?', (f'batch:{run_id}',))
    if row is None:
        return None
    run = json.loads(row['value'])
    if not isinstance(run, dict) or run.get('schema') != BATCH_SCHEMA or _digest(run.get('manifest')) != run_id or _digest(run.get('cursor')) != run.get('cursorHash'):
        raise ValueError('Batch journal identity is invalid; cached results were not reused')
    report = run.get('report')
    if report is not None:
        manifest = run['manifest']
        policy = manifest['agent']['policy']
        final_policy = run['cursor']['policy']
        if (_digest(report) != run.get('reportHash') or report.get('runId') != run_id
                or any(report.get(key) != value for key, value in manifest.items())
                or report.get('agentAfter') != run['cursor']
                or report.get('recordHashes') != run['recordHashes']
                or report.get('policyBefore') != (policy['parameter_hash'] if policy else None)
                or report.get('policyAfter') != (final_policy['parameter_hash'] if final_policy else None)):
            raise ValueError('Cached report is not bound to its experiment and policy state')
    return run


def _resume_agent(brain: SlaiBrain, config: BatchConfig, cursor: dict[str, Any]) -> None:
    """Resume only the recorded policy; explicitly restore its opponent/RNG snapshot.

    A policy checkpoint is never silently rolled back. The normal verified checkpoint
    selector must already have loaded the policy recorded by this journal.
    """
    current = _agent_state(brain, config)
    old_policy, new_policy = copy.deepcopy(cursor['policy']), copy.deepcopy(current['policy'])
    for policy in (old_policy, new_policy):
        if policy is not None:
            policy.pop('random_state', None)
    if current['mode'] != cursor['mode'] or old_policy != new_policy:
        raise ValueError('Cannot resume: loaded policy/checkpoint differs from the batch cursor; select its checkpoint or start a new experiment')
    snapshots = {}
    for key, snapshot in cursor['opponents'].items():
        model = OpponentModel(key)
        if set(snapshot) != set(vars(model)) or snapshot.get('key') != key:
            raise ValueError('Cannot resume: opponent snapshot is incompatible')
        vars(model).update(copy.deepcopy(snapshot))
        snapshots[key] = model
    if cursor['policy'] is not None:
        service = brain.learner.services['chronos.style']
        service.policy._rng.bit_generator.state = copy.deepcopy(cursor['policy']['random_state'])
    brain.book.models.update(snapshots)


def _learner_settings(brain: SlaiBrain) -> dict[str, Any]:
    return {'seed': brain.learner.seed, 'hyper': copy.deepcopy(brain.learner.hyper),
            'shaping': brain.learner.shaping, 'minEpisodes': brain.learner.min_episodes,
            'maxEpisodes': brain.learner.max_episodes, 'autosaveEvery': brain.learner.autosave_every,
            'persistent': brain.learner.state_dir is not None}


def _prepare_run(config: BatchConfig, brain: SlaiBrain, store: Store) -> tuple[str, dict[str, Any]]:
    service = brain.learner.services.get('chronos.style')
    if brain.learner.mode != config.mode:
        raise ValueError('Batch mode must match the supplied learner mode')
    if brain.config.opponent_learning != config.brain_learning():
        raise ValueError('The brain\'s opponent_learning must match the batch\'s opponent_adaptation')
    if brain.learner.live or (service is not None and (service.store.live_count() or service.store.pending_count())):
        raise ValueError('Start a batch with no live or pending learning episodes; finish, abort or flush them first')
    settings = asdict(config)
    settings.pop('resume_run_id')
    settings.pop('checkpoint_version')  # the resolved checkpoint identity below is authoritative
    verified = (type(brain) is SlaiBrain and type(brain.learner) is ChronosLearner
                and type(brain.book) is ModelBook and type(brain.tactics) is TacticStore
                and not any(stage.state == 'ready' for stage in brain.bridge.stages.values()))
    manifest = {'schema': BATCH_SCHEMA, 'config': settings, 'rules': R.RULES_VERSION,
                'learningFingerprint': schema_fingerprint(), 'code': _code_identity(),
                'brainConfig': asdict(brain.config), 'tactics': copy.deepcopy(brain.tactics.by_id),
                'learnerConfig': _learner_settings(brain),
                'agent': _agent_state(brain, config), 'cacheable': verified}
    if not verified:
        # Optional external agents have no complete snapshot contract. Never claim a
        # verified cache identity for hidden mutable agent state.
        manifest['externalAgentRun'] = uuid.uuid4().hex
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    if config.resume_run_id:
        if not verified:
            raise ValueError('Cannot verify a resume with active optional agents')
        run = _load_run(store, config.resume_run_id)
        if run is None:
            raise ValueError('Unknown batch run ID; legacy unbound batches cannot be resumed as verified experiments')
        expected = {k: v for k, v in run['manifest'].items() if k != 'agent'}
        actual = {k: v for k, v in manifest.items() if k != 'agent'}
        if expected != actual:
            raise ValueError('Cannot resume: experiment configuration, code, tactics or schema changed')
        _resume_agent(brain, config, run['cursor'])
        return config.resume_run_id, run
    run_id = _digest(manifest)
    run = _load_run(store, run_id)
    if run is None:
        state = copy.deepcopy(manifest['agent'])
        run = {'schema': BATCH_SCHEMA, 'manifest': manifest, 'cursor': state, 'cursorHash': _digest(state),
               'recordHashes': {}, 'report': None}
        _save_run(store, run_id, run)
    elif run['manifest'] != manifest:
        raise ValueError('Batch manifest collision; cached results were not reused')
    elif run['report'] is None and _digest(manifest['agent']) != run['cursorHash']:
        raise ValueError(f'Experiment has progressed; explicitly resume it with --resume-run {run_id}')
    return run_id, run


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins = sum(r['result'] == 'win' for r in records)
    draws = sum(r['result'] == 'draw' for r in records)
    lat = sorted(v for r in records for v in r['decisionMs'])
    sims = sum(r['simulations'] for r in records)
    search_ms = sum(r['searchMs'] for r in records)
    return {'games': n, 'wins': wins, 'losses': n-wins-draws, 'draws': draws,
            'score': (wins + .5*draws)/n if n else 0.0, 'scoreInterval': stats.score_summary(records),
            'coreAdvantage': statistics.mean(r['coreAdvantage'] for r in records) if n else 0.0,
            'strategosSurvival': statistics.mean(r['strategosAlive'] for r in records) if n else 0.0,
            'illegalPlans': sum(r.get('illegalPlans', 0) for r in records), 'decisions': len(lat),
            'decisionMeanMs': statistics.mean(lat) if lat else 0.0, 'decisionP95Ms': lat[max(0, math.ceil(.95*len(lat))-1)] if lat else 0.0,
            'simulations': sims, 'simulationsPerSecond': sims/(search_ms/1000) if search_ms else 0.0,
            'agentUsage': {stage: sum(r['agentUsage'].get(stage, 0) for r in records)
                           for stage in sorted({s for r in records for s in r['agentUsage']})}}


def run_batch(config: BatchConfig, directory: Path, *, brain: SlaiBrain | None = None) -> dict[str, Any]:
    config.validate()
    slai.activate(slai.find_slai_root())
    directory.mkdir(parents=True, exist_ok=True)
    store = Store(directory / config.namespace / config.mode)
    owns_brain = brain is None
    if brain is None:
        bridge = SlaiBridge(enabled=())
        learner = ChronosLearner(config.mode, None if config.memory_policy or config.mode == 'off' else directory / 'policy', seed=config.seed)
        if config.mode != 'off' and not learner.active():
            store.close()
            bridge.close()
            raise RuntimeError(learner.error or 'the actual SLAI learning service is unavailable')
        if config.checkpoint_version:
            restored = learner.restore(config.checkpoint_version)
            if restored.get('status') != 'ok':
                store.close()
                bridge.close()
                raise RuntimeError(f'checkpoint selection failed: {restored}')
        brain = SlaiBrain(bridge, learner, TacticStore(directory / config.namespace / config.mode / 'knowledge.sqlite3', load_library(Path(__file__).parent / 'data/tactics.json')),
                          ModelBook(store.load_model, store.save_model),
                          BrainConfig(think_ms=config.think_ms, samples=config.samples, per_style=config.per_style,
                                      opponent_learning=config.brain_learning()), seed=config.seed)
    records: list[dict[str, Any]] = []
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        run_id, run = _prepare_run(config, brain, store)
        manifest = run['manifest']
        initial_policy = manifest['agent']['policy']
        initial_hash = initial_policy['parameter_hash'] if initial_policy else None
        reused = 0

        def cached_result(match: Match, game: int) -> dict[str, Any]:
            saved = next((d['batchResult'] for d in match.decisions if 'batchResult' in d), None)
            if (not match.over or saved is None or saved.get('experimentId') != run_id or saved.get('game') != game
                    or saved.get('id') != match.id or run['recordHashes'].get(str(game)) != _digest(saved)):
                raise ValueError('Cached game result is missing or is not bound to this experiment')
            side = saved.get('side')
            expected_result = ('draw' if match.outcome.winner is None else
                               'win' if match.outcome.winner == side else 'loss')
            if (side != game % 2 or saved.get('result') != expected_result or saved.get('size') != match.rules.size
                    or saved.get('reason') != match.outcome.reason):
                raise ValueError('Cached game result disagrees with its match')
            return copy.deepcopy(saved)

        def save_progress(match: Match | None = None) -> None:
            run['cursor'] = _agent_state(brain, config)
            run['cursorHash'] = _digest(run['cursor'])
            with store.db.transaction():
                if match is not None:
                    store.save_match(match)
                _save_run(store, run_id, run)

        if run['report'] is not None:
            for game in range(config.games):
                match = store.load_match(f'batch-{run_id}-{game}')
                if match is None:
                    raise ValueError('Completed experiment is missing a bound game record')
                records.append(cached_result(match, game))
            report = copy.deepcopy(run['report'])
            report['records'] = records
            report['cache'] = {'reusedGames': len(records), 'executedGames': 0, 'explicitResume': config.resume_run_id is not None}
            return report
        # Game pairs share board, seed and opponent, with the SLAI starting side reversed.
        for game in range(config.games):
            pair = game // 2
            side = game % 2
            size = config.sizes[(pair // len(config.opponents)) % len(config.sizes)]
            opponent = config.opponents[min(len(config.opponents)-1, pair*len(config.opponents)//max(1, math.ceil(config.games/2)))] if config.curriculum else config.opponents[pair % len(config.opponents)]
            match_id = f'batch-{run_id}-{game}'
            old = store.load_match(match_id)
            if old is not None and old.over:
                records.append(cached_result(old, game))
                reused += 1
                continue
            seats = [{'kind': 'slai'}, {'kind': 'slai'}]
            if opponent != 'self':
                seats[1-side] = {'kind': 'npc', 'level': opponent}
            match = old or Match(match_id, 'slai-slai' if opponent == 'self' else 'npc-slai',
                                 R.Rules(size=size, max_turns=config.max_turns, moves_per_turn=config.moves_per_turn,
                                         tactical_delays=config.tactical_delays, max_delays=config.max_delays, cavalry=config.cavalry), seats, seed=config.seed+pair)
            if old is None:
                match.begin_deployment()
                for seat in (0, 1):
                    formation = config.formations[(pair + int(seat != side)) % len(config.formations)]
                    army = config.armies[(pair + int(seat != side)) % len(config.armies)]
                    if 'adaptive' in (formation, army):
                        picked = brain.select_deployment(match.rules, seat, 'slai' if opponent == 'self' or seat != side else f'npc:{opponent}', config.seed+pair)
                        army = picked[0] if army == 'adaptive' else parse_army(army)
                        formation = picked[1] if formation == 'adaptive' else formation
                    else:
                        army = parse_army(army)
                    if formation == 'custom':
                        zone = R.deployment_zone(match.rules, seat)
                        tiles = [zone[c if seat == 0 else len(zone)-1-c] for c in config.custom_slots]
                    else:
                        tiles = R.formation_tiles(match.rules, seat, formation, army)
                    match.submit_formation(seat, tiles, army)
            start = next((d['batchStart'] for d in match.decisions if 'batchStart' in d), None)
            if start is None:
                if old is not None:
                    raise ValueError('Partial game has no verified experiment identity')
                state = _agent_state(brain, config)
                start = {'experimentId': run_id, 'agentHash': _digest(state), 'policy': copy.deepcopy(state['policy'])}
                match.decisions.append({'batchStart': start})
                save_progress(match)
            elif start.get('experimentId') != run_id:
                raise ValueError('Partial game belongs to another experiment')
            npc = Npc(opponent if opponent != 'self' else 'veteran', config.seed+pair)
            lat, simulations, search_ms, stages, truncated_searches = [], 0, 0.0, {}, 0
            while not match.over:
                if match.phase == 'choice':
                    for seat in (0, 1):
                        if match.needs_choice(seat):
                            match.submit_choice(seat, R.CONTINUE)
                    save_progress(match)
                    continue
                plans = []
                for seat in (0, 1):
                    seed = decision_seed(config.seed, pair, match.turn, seat)
                    if match.kind(seat) == 'slai':
                        brain.rng.seed(seed)
                        plan, why = brain.decide_plan(match, seat)
                        lat.append(why['ms'])
                        simulations += why['search']['simulations']
                        search_ms += why['ms']
                        truncated_searches += int(why['search']['truncated'])
                        for stage, how in why['stages'].items():
                            key = f'{stage}:{"real" if how.startswith("real") else "fallback" if how.startswith(("lite", "unavailable", "prior")) else "off"}'
                            stages[key] = stages.get(key, 0) + 1
                    else:
                        npc.rng.seed(seed)
                        plan = npc.plan(match.state, seat)
                    R.validate_plan(match.state, seat, plan)
                    plans.append(plan)
                for seat in (0, 1):
                    match.submit_plan(seat, plans[seat])
                record = match.resolve()
                brain.observe(match, record)
                save_progress(match)
            # Save the finished match before rewarding; durable learner claims prevent a second reward
            # if a process stops between policy update, checkpoint and this batch's result write.
            store.save_match(match)
            learning = brain.finish(match)
            after = _agent_state(brain, config)
            points = match.state.core_points()
            result = {'game': game, 'id': match_id, 'side': side, 'size': size, 'opponent': opponent,
                      'result': 'draw' if match.outcome.winner is None else 'win' if match.outcome.winner == side else 'loss',
                      'reason': match.outcome.reason, 'turns': len(match.history), 'coreAdvantage': points[side]-points[1-side],
                      'strategosAlive': int(match.state.strategos_alive(side)), 'decisionMs': lat,
                      'simulations': simulations, 'searchMs': search_ms, 'agentUsage': stages, 'learning': learning,
                      'illegalPlans': 0, 'resumedPartialEpisode': old is not None, 'truncatedSearches': truncated_searches,
                      'experimentId': run_id, 'agentBefore': start['agentHash'], 'agentAfter': _digest(after),
                      'policyBefore': start['policy'], 'policyAfter': after['policy']}
            match.decisions.append({'batchResult': result})
            run['recordHashes'][str(game)] = _digest(result)
            save_progress(match)
            records.append(result)
        brain.learner.flush()
        final_state = _agent_state(brain, config)
        final_policy = final_state['policy']
        final_hash = final_policy['parameter_hash'] if final_policy else None
        if config.mode == 'evaluate' and (final_hash != initial_hash or (initial_policy is not None and
                (final_policy['state_hash'], final_policy['behavior_fingerprint'], final_policy['hyperparameter_hash']) !=
                (initial_policy['state_hash'], initial_policy['behavior_fingerprint'], initial_policy['hyperparameter_hash']))):
            raise RuntimeError('policy-frozen evaluation changed the policy')
        if config.adaptation() == 'frozen' and final_state['opponents'] != manifest['agent']['opponents']:
            raise RuntimeError('frozen evaluation changed an opponent model')
        if (_code_identity() != manifest['code'] or asdict(brain.config) != manifest['brainConfig']
                or brain.tactics.by_id != manifest['tactics'] or _learner_settings(brain) != manifest['learnerConfig']):
            raise RuntimeError('Experiment code or fixed settings changed during execution; results were not certified')
        report = {**manifest, 'runId': run_id, 'summary': summarize(records), 'records': records,
                  'policyBefore': initial_hash, 'policyAfter': final_hash, 'learning': brain.learner.status(),
                  'agentAfter': final_state, 'cache': {'reusedGames': reused, 'executedGames': config.games-reused,
                      'explicitResume': config.resume_run_id is not None},
                  'recordHashes': copy.deepcopy(run['recordHashes']),
                  'evaluationScope': ({'frozen': 'policy and opponent models frozen (whole agent)',
                                       'session': 'policy frozen; opponent models adapt in memory from their initial state and are not saved',
                                       'persist': 'training: policy and opponent models learn and are saved'}[config.adaptation()] if config.mode != 'off'
                                      else 'no learner: search only'),
                  'cpuSeconds': time.process_time()-cpu_start, 'wallSeconds': time.perf_counter()-wall_start,
                  'pythonPeakBytes': tracemalloc.get_traced_memory()[1],
                  'opponentModels': {k: m.view() for k, m in brain.book.models.items()},
                  'limits': ['Finite sampled opponent plans do not prove a forced win.',
                             'Self-play results measure mechanics and training, not strength against held-out opponents.',
                             'Python allocation tracing adds overhead; latency comparisons need identical instrumentation.']}
        if config.mode == 'train' and not config.memory_policy and owns_brain:
            restored = ChronosLearner('evaluate', directory / 'policy', seed=config.seed)
            try:
                restored_policy = restored.services.get('chronos.style')
                report['checkpointValidated'] = (restored.active() and restored_policy is not None
                    and restored_policy.policy.parameter_hash == final_hash
                    and restored_policy.policy.state_hash == final_policy['state_hash'])
                if not report['checkpointValidated']:
                    raise RuntimeError(f'checkpoint validation failed: {restored.error}')
            finally:
                restored.close()
        output = directory / f'{config.mode}-{run_id}.json'
        run['report'] = {key: copy.deepcopy(value) for key, value in report.items() if key != 'records'}
        save_progress()
        output.write_text(json.dumps(report, indent=2, default=str)+'\n', encoding='utf-8')
        return report
    finally:
        if not already_tracing:
            tracemalloc.stop()
        if owns_brain:
            brain.learner.close()
            if brain.tactics.repo is not None:
                brain.tactics.repo.close()
            brain.bridge.close()
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True, help='isolated simulation output and policy directory')
    parser.add_argument('--mode', choices=('off', 'evaluate', 'train'), default='evaluate')
    parser.add_argument('--games', type=int, default=24)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--sizes', type=int, nargs='+', default=list(R.SIZES))
    parser.add_argument('--opponents', nargs='+', choices=('rookie', 'regular', 'veteran', 'self'), default=['rookie', 'regular', 'veteran', 'self'])
    parser.add_argument('--samples', type=int, default=12)
    parser.add_argument('--per-style', type=int, default=3)
    parser.add_argument('--think-ms', type=int, default=1000)
    parser.add_argument('--max-turns', type=int, default=40)
    parser.add_argument('--moves-per-turn', type=int, choices=R.MATCH_MOVE_LIMITS, default=5)
    parser.add_argument('--tactical-delays', action='store_true')
    parser.add_argument('--max-delays', type=int, choices=(0, 1), default=1)
    parser.add_argument('--formations', nargs='+', choices=(*R.FORMATION_NAMES, 'adaptive'), default=['classic'])
    parser.add_argument('--armies', nargs='+', default=[str(R.CLASSIC_SCOUTS)], help="per seat: Scouts (2-7), 'scouts/cavalry' such as 6/2 (Cavalry needs --cavalry), or adaptive; Wardens fill the rest")
    parser.add_argument('--cavalry', action='store_true', help='let a side field up to two Cavalry (13x13 and 15x15 only)')
    parser.add_argument('--custom-slots', type=int, nargs='+', help='piece-index order mapped to portable home-rank slots (as many as an army has pieces)')
    parser.add_argument('--curriculum', action='store_true')
    parser.add_argument('--memory-policy', action='store_true', help='explicitly disable durable checkpoints for a mechanics experiment')
    parser.add_argument('--opponent-adaptation', dest='opponent_adaptation', choices=('frozen', 'session', 'persist'),
                        help='frozen: the whole agent is frozen (default for evaluation); session: opponent models adapt in memory only; persist: training (default for train)')
    parser.add_argument('--namespace', default='default', help='isolates this run family: its opponent-model store lives in <data-dir>/<namespace>/<mode>')
    parser.add_argument('--checkpoint-version', help='explicit verified SLAI checkpoint to evaluate or continue training')
    parser.add_argument('--resume-run', dest='resume_run_id', help='explicitly resume a verified batch ID; its code/configuration and policy checkpoint must match')
    parser.add_argument('--reference-report', type=Path, help='matched frozen evaluation to compare against')
    args = vars(parser.parse_args(argv))
    directory = args.pop('data_dir')
    reference = args.pop('reference_report')
    args['sizes'], args['opponents'] = tuple(args['sizes']), tuple(args['opponents'])
    args['formations'] = tuple(args['formations'])
    args['armies'] = tuple(args['armies'])
    if args['custom_slots'] is not None:
        args['custom_slots'] = tuple(args['custom_slots'])
    try:
        report = run_batch(BatchConfig(**args), directory)
        if reference:
            baseline = json.loads(reference.read_text(encoding='utf-8'))
            report['comparison'] = compare_evaluations(baseline, report)
            (directory / f'{args["mode"]}-{report["runId"]}.json').write_text(json.dumps(report, indent=2, default=str)+'\n', encoding='utf-8')
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, str(exc)+'\n')
    print(json.dumps({'runId': report['runId'], **report['summary']}, indent=2))
    return 0


def compare_evaluations(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Flag clear degradation only between matched frozen experiments; never promote on training wins."""
    fields = ('schema', 'config', 'rules', 'learningFingerprint', 'code', 'brainConfig', 'tactics',
              'learnerConfig', 'agent', 'cacheable')
    for report in (baseline, candidate):
        if (not isinstance(report, dict) or report.get('schema') != BATCH_SCHEMA or not report.get('cacheable')
                or any(key not in report for key in (*fields, 'agentAfter', 'summary', 'policyBefore', 'policyAfter'))):
            raise ValueError('comparison requires verified, state-bound evaluation reports')
        manifest = {key: report[key] for key in fields}
        if _digest(manifest) != report.get('runId'):
            raise ValueError('evaluation manifest identity does not match its run ID')
        policy = report['agent']['policy']
        if policy is None or policy['parameter_hash'] != report.get('policyBefore'):
            raise ValueError('evaluation results are not attributed to their initial policy')
        records = report.get('records', [])
        if (len(records) != report['config']['games'] or {r.get('game') for r in records} != set(range(len(records)))
                or any(r.get('experimentId') != report['runId'] or
                       r.get('id') != f"batch-{report['runId']}-{r['game']}" or
                       report.get('recordHashes', {}).get(str(r['game'])) != _digest(r) for r in records)):
            raise ValueError('evaluation records are missing or bound to another experiment')
        for record in records:
            for name in ('policyBefore', 'policyAfter'):
                observed = record.get(name)
                if observed is None or any(observed.get(key) != policy[key] for key in
                        ('parameter_hash', 'state_hash', 'hyperparameter_hash', 'behavior_fingerprint', 'schema_fingerprint')):
                    raise ValueError('an evaluation game used a different policy')
        actual = summarize(records)
        if any(actual[key] != report['summary'].get(key) for key in ('games', 'wins', 'losses', 'draws', 'score')):
            raise ValueError('evaluation summary disagrees with its bound records')
        final_policy = report['agentAfter']['policy']
        if (final_policy is None or final_policy['parameter_hash'] != report.get('policyAfter')
                or any(policy[key] != final_policy[key] for key in ('parameter_hash', 'state_hash', 'behavior_fingerprint'))):
            raise ValueError('evaluation policy was not frozen')
    def learner_identity(report: dict[str, Any]) -> dict[str, Any]:
        # Where the policy came from (a fresh in-memory policy or a stored checkpoint) is what a learned-versus-unlearned comparison varies; it is attributed by each
        # report's policy hashes (checked above), so only the settings that shape behaviour must match.
        return {k: v for k, v in report['learnerConfig'].items() if k != 'persistent'}
    if (any(baseline[key] != candidate[key] for key in ('learningFingerprint', 'code', 'brainConfig', 'tactics'))
            or learner_identity(baseline) != learner_identity(candidate) or baseline['agent']['opponents'] != candidate['agent']['opponents']):
        raise ValueError('comparison requires the same code, settings and initial opponent state')
    keys = ('games', 'seed', 'sizes', 'opponents', 'samples', 'per_style', 'think_ms', 'max_turns', 'curriculum', 'opponent_adaptation')
    if baseline.get('rules') != candidate.get('rules') or any(
        json.dumps(baseline['config'].get(k)) != json.dumps(candidate['config'].get(k)) for k in keys
    ) or any(r['config']['mode'] != 'evaluate' for r in (baseline, candidate)):
        raise ValueError('comparison requires matched frozen evaluations under the same rules')
    comparison = stats.paired_difference(baseline['records'], candidate['records'])
    return {'status': comparison['status'], 'reason': comparison['reason'], 'scoreDifference': comparison['mean'], 'pairedDifference': comparison,
            'automaticPromotion': False,
            'rollback': 'Use ChronosLearner.restore(version, checkpoint=True) in train mode to record an explicit verified rollback.'}


if __name__ == '__main__':
    raise SystemExit(main())
