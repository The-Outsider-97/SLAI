"""Offline command line for preparing, training, evaluating and releasing pairs.

Nothing here runs on import, opens a network connection, uploads an artifact or
overwrites a previous run.  Promotion is a separate, explicit command.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence

from src.agents.stem.modules.domain_bundle import LoadedPair, load_pair, load_surrogate_bundle
from src.agents.stem.modules.domain_contracts import canonical_bytes, check_contract_against_adapter, digest_bytes
from src.agents.stem.modules.domain_runtime import DomainModelSettings
from src.agents.stem.utils.stem_errors import STEMError
from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from ..utils.training_errors import DomainBudgetError, DomainModelTrainingError, DomainPromotionError
from .artifacts import (Checkpoints, backend_versions, code_digest, dumps_pretty, export_pair_bundle,
                        export_surrogate_bundle, publish_approved_pair, read_json, revoke_pair, source_commit,
                        timestamp, utc_now, write_json)
from .dataset import Dataset, load_dataset, prepare_dataset
from .evaluation import FAILED, PASSED, benchmark_pair, evaluate_pair
from .fit import fit_surrogate, fit_uncertainty
from .settings import TargetPlan, TrainingSettings, load_settings

logger = get_logger("Domain Model Trainer")
printer = PrettyPrinter()

EXIT_OK, EXIT_INVALID, EXIT_GATES_FAILED, EXIT_INCONCLUSIVE, EXIT_RUNTIME, EXIT_PROMOTION = 0, 2, 3, 4, 5, 6
RUN_SCHEMA = "slai.domain.run/1"
MODELS = ("surrogate", "uncertainty", "both")


@contextmanager
def _quiet_reference_checks() -> Iterator[None]:
    """Bulk sampling would otherwise print one engineering-check warning per
    out-of-limit case.  Reference failures are still counted and reported."""
    target = logging.getLogger("Base Engineering")
    previous = target.level
    target.setLevel(logging.ERROR)
    try:
        yield
    finally:
        target.setLevel(previous)


def _invalid(message: str, **context: Any) -> DomainModelTrainingError:
    return DomainModelTrainingError(message, code="domain_invalid_request", context=context)


class Invocation:
    """Validated common options of one command."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.settings: TrainingSettings = load_settings(args.config)
        budgets = self.settings.section("budgets")
        self.seed = self.settings.section("split")["seed"] if args.seed is None else args.seed
        if not 0 <= self.seed < 2**31:
            raise _invalid("--seed is out of range")
        self.workers = 1 if args.workers is None else args.workers
        if not 1 <= self.workers <= budgets["max_workers"]:
            raise _invalid("--workers exceeds budgets.max_workers", max_workers=budgets["max_workers"])
        timeout = budgets["timeout_seconds"] if args.timeout is None else args.timeout
        if not 0 < timeout <= budgets["timeout_seconds"]:
            raise _invalid("--timeout exceeds budgets.timeout_seconds", maximum=budgets["timeout_seconds"])
        self.deadline = time.monotonic() + timeout
        if args.max_samples is not None and not 100 <= args.max_samples <= budgets["max_samples"]:
            raise _invalid("--max-samples must be between 100 and budgets.max_samples")

    def require(self, name: str) -> Any:
        value = getattr(self.args, name.replace("-", "_"), None)
        if value in (None, ""):
            raise _invalid(f"--{name} is required for this command")
        return value

    def dataset(self) -> Dataset:
        dataset = load_dataset(self.require("dataset"), self.settings)
        if self.args.target and self.args.target != dataset.contract.target_id:
            raise _invalid("--target does not match the dataset", dataset_target=dataset.contract.target_id)
        return dataset


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def command_prepare(run: Invocation) -> Dict[str, Any]:
    plan = run.settings.plan(run.require("target"))
    destination = None if run.args.dry_run else Path(run.require("run-dir"))
    manifest = prepare_dataset(
        plan, run.settings, destination, seed=run.seed,
        source=Path(run.args.source) if run.args.source else None, max_samples=run.args.max_samples,
        workers=run.workers, deadline=run.deadline)
    return {"command": "prepare", "dry_run": run.args.dry_run, "target_id": plan.contract.target_id,
            "dataset": None if destination is None else str(destination),
            "content_digest": manifest["content_digest"], "counts": manifest["counts"],
            "rejected": manifest["rejected_count"], "reference_failure_rate": manifest["failed_reference_rate"],
            "exit_code": EXIT_OK}


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def _identity(run: Invocation, dataset: Dataset, model: str, surrogate_digest: Optional[str]) -> Dict[str, Any]:
    return {"schema": RUN_SCHEMA, "target_id": dataset.contract.target_id, "model": model,
            "dataset_digest": dataset.content_digest, "contract_digest": dataset.contract.digest,
            "config_digest": run.settings.target_digest(dataset.contract.target_id), "seed": run.seed,
            "code_digest": code_digest(), "backend": backend_versions()["backend"],
            "surrogate_digest": surrogate_digest}


def _provenance(run: Invocation, dataset: Dataset, elapsed: float, **extra: Any) -> Dict[str, Any]:
    return {"dataset_digest": dataset.content_digest, "split_digests": dict(dataset.manifest["split_digests"]),
            "split_seed": dataset.manifest["split"]["seed"], "split_strategy": dataset.manifest["split"]["strategy"],
            "source": dict(dataset.manifest["source"]), "counts": dict(dataset.manifest["counts"]),
            "config_digest": run.settings.target_digest(dataset.contract.target_id), "seed": run.seed,
            "source_commit": source_commit(), "code_digest": code_digest(), "backend": backend_versions(),
            "training_elapsed_seconds": elapsed, **extra}


def _attach_verdict(run: Invocation, plan: TargetPlan, dataset: Dataset, pair: LoadedPair, run_dir: Path,
                    result: Dict[str, Any]) -> None:
    """Evaluate a combined run once; a resumed run reports the same verdict."""
    path = run_dir / "evaluation.json"
    evaluation = read_json(path) if path.is_file() else None
    if evaluation is None or evaluation.get("pair_digest") != pair.pair_digest:
        evaluation = evaluate_pair(plan, dataset, pair, seed=run.seed,
                                   config_digest=run.settings.target_digest(dataset.contract.target_id),
                                   deadline=run.deadline)
        write_json(path, evaluation)
    result.update(verdict=evaluation["verdict"], evaluation=str(path),
                  exit_code=_verdict_exit(evaluation["verdict"], run.args.require_gates))


def command_train(run: Invocation) -> Dict[str, Any]:
    model = run.require("model")
    dataset = run.dataset()
    plan = run.settings.plan(dataset.contract.target_id)
    existing = None
    if model == "uncertainty":
        existing = load_surrogate_bundle(run.require("surrogate"))
        if existing.surrogate.contract.digest != dataset.contract.digest:
            raise _invalid("The surrogate was built for a different target contract")
        if existing.manifest["provenance"].get("dataset_digest") != dataset.content_digest:
            raise _invalid("The surrogate was trained on a different dataset; isolation cannot be guaranteed")
        if existing.manifest["provenance"].get("seed") != run.seed:
            raise _invalid("--seed must match the surrogate run")
    elif run.args.surrogate:
        raise _invalid("--surrogate is only valid with --model uncertainty")
    identity = _identity(run, dataset, model, existing.surrogate_digest if existing else None)
    if run.args.dry_run:
        return {"command": "train", "dry_run": True, "identity": identity,
                "counts": dataset.manifest["counts"], "exit_code": EXIT_OK}

    run_dir = Path(run.require("run-dir")).expanduser().resolve()
    identity_path = run_dir / "run_identity.json"
    output = run_dir / ("surrogate" if model == "surrogate" else "bundle")
    if run_dir.exists():
        if not run.args.resume:
            raise _invalid("Run directory already exists; use --resume or choose a new one", path=str(run_dir))
        if not identity_path.is_file() or read_json(identity_path) != identity:
            raise _invalid("--resume refused: the run identity differs (data, config, code, seed or model)")
    else:
        if run.args.resume:
            raise _invalid("--resume needs an existing run directory")
        run_dir.mkdir(parents=True)
        write_json(identity_path, identity)

    result: Dict[str, Any] = {"command": "train", "model": model, "run_dir": str(run_dir),
                              "bundle": str(output), "exit_code": EXIT_OK}
    if output.exists():
        # A published bundle is final; resuming only re-verifies it.
        loaded = load_surrogate_bundle(output) if model == "surrogate" else load_pair(output)
        result.update(already_complete=True, surrogate_digest=loaded.surrogate_digest)
        if model == "both":
            _attach_verdict(run, plan, dataset, loaded, run_dir, result)
        return result
    checkpoints = Checkpoints(run_dir / "checkpoints")
    started = time.perf_counter()
    if existing is None:
        surrogate, surrogate_report = fit_surrogate(dataset, plan, run.settings, seed=run.seed,
                                                    checkpoints=checkpoints, deadline=run.deadline)
        selection = surrogate_report["selection"]
        surrogate_elapsed = time.perf_counter() - started
    else:
        surrogate = existing.surrogate
        selection = existing.manifest["provenance"]["selection"]
        surrogate_report = {"selection": selection, "reused_from": existing.surrogate_digest}
        surrogate_elapsed = float(existing.manifest["provenance"].get("training_elapsed_seconds", 0.0))
    report: Dict[str, Any] = {"identity": identity, "surrogate": surrogate_report, "started_at": timestamp()}
    if model == "surrogate":
        export_surrogate_bundle(output, surrogate, _provenance(run, dataset, surrogate_elapsed,
                                                               selection=selection))
        result.update(surrogate_digest=load_surrogate_bundle(output).surrogate_digest, selection=selection,
                      checkpoints_reused=checkpoints.reused)
    else:
        surrogate_digest = existing.surrogate_digest if existing else digest_bytes(
            canonical_bytes(surrogate.to_payload()) + b"\n")
        dum_started = time.perf_counter()
        uncertainty, uncertainty_report = fit_uncertainty(
            dataset, plan, run.settings, surrogate, surrogate_digest, selection, seed=run.seed,
            checkpoints=checkpoints, deadline=run.deadline)
        elapsed = surrogate_elapsed + time.perf_counter() - dum_started
        export_pair_bundle(output, surrogate, uncertainty, _provenance(
            run, dataset, elapsed, selection=selection, uncertainty_tuning=uncertainty_report["tuning"],
            alpha=plan.alpha))
        pair = load_pair(output)
        report["uncertainty"] = uncertainty_report
        result.update(pair_digest=pair.pair_digest, content_digest=pair.manifest["content_digest"],
                      version=pair.version, selection=selection, active_method=uncertainty.active_method,
                      checkpoints_reused=checkpoints.reused, training_seconds=round(elapsed, 3))
        if model == "both":
            _attach_verdict(run, plan, dataset, pair, run_dir, result)
    write_json(run_dir / "training_report.json", report)
    return result


# ---------------------------------------------------------------------------
# evaluate / benchmark
# ---------------------------------------------------------------------------
def _verdict_exit(verdict: str, required: bool) -> int:
    if not required or verdict == PASSED:
        return EXIT_OK
    return EXIT_GATES_FAILED if verdict == FAILED else EXIT_INCONCLUSIVE


def _report_path(run: Invocation, kind: str, bundle: Path, digest: str) -> Path:
    base = Path(run.args.run_dir).expanduser().resolve() if run.args.run_dir else bundle.parent
    stamp = utc_now().strftime("%Y%m%dt%H%M%S%fz")
    path = base / f"{kind}-{digest[:12]}-{stamp}.json"
    if path.exists():
        raise _invalid("Report already exists", path=str(path))
    return path


def _measure(run: Invocation, kind: str) -> Dict[str, Any]:
    dataset = run.dataset()
    pair = load_pair(run.require("bundle"))
    if pair.contract.digest != dataset.contract.digest \
            or pair.manifest["provenance"].get("dataset_digest") != dataset.content_digest:
        raise _invalid("The bundle was not trained from this dataset")
    plan = run.settings.plan(dataset.contract.target_id)
    seed = int(pair.manifest["provenance"].get("seed", run.seed))
    if kind == "evaluation":
        report = evaluate_pair(plan, dataset, pair, seed=seed, record=not run.args.dry_run,
                               config_digest=run.settings.target_digest(dataset.contract.target_id),
                               deadline=run.deadline)
    else:
        report = benchmark_pair(plan, run.settings, dataset, pair, seed=seed, deadline=run.deadline)
    path = None
    if not run.args.dry_run:
        path = _report_path(run, kind, pair.directory, pair.pair_digest)
        write_json(path, report)
    summary = {"command": "evaluate" if kind == "evaluation" else "benchmark",
               "target_id": report["target_id"], "pair_digest": pair.pair_digest, "verdict": report["verdict"],
               "unmet_gates": [{k: g[k] for k in ("gate", "status", "reason", "declared", "observed")}
                               for g in report["gates"] if g["status"] != PASSED],
               "report": None if path is None else str(path),
               "exit_code": _verdict_exit(report["verdict"], run.args.require_gates)}
    if kind == "evaluation":
        summary["highlights"] = {
            "mae": report["surrogate"]["mae"], "p99": report["surrogate"]["p99"],
            "acceptance_rate": report["selective_use"]["acceptance_rate"],
            "active_method": report["uncertainty"]["active_method"],
            "coverage": (report["uncertainty"]["methods"][report["uncertainty"]["active_method"]]
                         .get("coverage"))}
    else:
        summary["highlights"] = {
            "reference_p50_ms": report["reference"]["p50_ms"], "end_to_end_p50_ms": report["end_to_end"]["p50_ms"],
            "net_speedup": report["net_speedup"], "break_even_requests": report["cost"]["break_even_requests"]}
    return summary


def command_evaluate(run: Invocation) -> Dict[str, Any]:
    return _measure(run, "evaluation")


def command_benchmark(run: Invocation) -> Dict[str, Any]:
    return _measure(run, "benchmark")


# ---------------------------------------------------------------------------
# promote / revoke
# ---------------------------------------------------------------------------
def _artifact_root(run: Invocation) -> Path:
    if run.args.artifact_root:
        return Path(run.args.artifact_root).expanduser().resolve()
    from src.agents.stem.utils.config_loader import get_config_section, load_global_config

    section = get_config_section("stem_domain_models", config=load_global_config())
    return DomainModelSettings.from_mapping(section).artifact_root


def command_promote(run: Invocation) -> Dict[str, Any]:
    dataset = run.dataset()
    pair = load_pair(run.require("bundle"))
    approver = run.require("approver")
    confirmed = run.require("confirm-digest")
    valid_days = run.require("valid-days")
    if confirmed != pair.pair_digest:
        raise DomainPromotionError("--confirm-digest does not match the bundle's pair digest",
                                   context={"pair_digest": pair.pair_digest})
    if pair.contract.digest != dataset.contract.digest \
            or pair.manifest["provenance"].get("dataset_digest") != dataset.content_digest:
        raise DomainPromotionError("The bundle was not trained from this dataset")
    adapter = check_contract_against_adapter(pair.contract)
    if adapter.cost_class != "numerical":
        raise DomainPromotionError(
            "Analytical fixtures are never promoted: they are neither expensive nor a validated release target",
            context={"adapter_id": adapter.adapter_id, "cost_class": adapter.cost_class})
    plan = run.settings.plan(dataset.contract.target_id)
    seed = int(pair.manifest["provenance"].get("seed", run.seed))
    # Gates are recomputed here; report files supplied by a caller are not trusted.
    evaluation = evaluate_pair(plan, dataset, pair, seed=seed, record=not run.args.dry_run,
                               config_digest=run.settings.target_digest(dataset.contract.target_id),
                               deadline=run.deadline)
    benchmark = benchmark_pair(plan, run.settings, dataset, pair, seed=seed, deadline=run.deadline)
    unmet = [g["gate"] for report in (evaluation, benchmark) for g in report["gates"] if g["status"] != PASSED]
    if evaluation["verdict"] != PASSED or benchmark["verdict"] != PASSED:
        raise DomainPromotionError("Candidate did not pass every declared gate", context={"unmet_gates": unmet})
    root = _artifact_root(run)
    if run.args.dry_run:
        return {"command": "promote", "dry_run": True, "eligible": True, "artifact_root": str(root),
                "exit_code": EXIT_OK}
    record = publish_approved_pair(
        pair, root, approver=approver, valid_days=valid_days, evaluation_report=evaluation,
        benchmark_report=benchmark, max_versions=run.settings.section("budgets")["max_versions_per_target"])
    return {"command": "promote", "target_id": pair.contract.target_id, "version": pair.version,
            "pair_digest": pair.pair_digest, "approval": str(record),
            "next_step": "Enable stem_domain_models and set this version in the STEM configuration.",
            "exit_code": EXIT_OK}


def command_revoke(run: Invocation) -> Dict[str, Any]:
    root = _artifact_root(run)
    target, version, reason = run.require("target"), run.require("version"), run.require("reason")
    if run.args.dry_run:
        return {"command": "revoke", "dry_run": True, "exit_code": EXIT_OK}
    record = revoke_pair(root, target, version, reason)
    return {"command": "revoke", "target_id": target, "version": version, "approval": str(record),
            "exit_code": EXIT_OK}


COMMANDS = {"prepare": command_prepare, "train": command_train, "evaluate": command_evaluate,
            "benchmark": command_benchmark, "promote": command_promote, "revoke": command_revoke}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="training YAML (default: src/training/configs/domain_models_config.yaml)")
    common.add_argument("--target", help="target_id declared in the training YAML")
    common.add_argument("--dataset", help="published dataset directory")
    common.add_argument("--run-dir", help="new run, dataset or report directory")
    common.add_argument("--bundle", help="candidate pair directory")
    common.add_argument("--seed", type=int)
    common.add_argument("--max-samples", type=int)
    common.add_argument("--workers", type=int, help="threads for reference calls that declare thread safety")
    common.add_argument("--timeout", type=float, help="seconds; checked between reference calls and fits")
    common.add_argument("--dry-run", action="store_true", help="validate and report without writing")
    common.add_argument("--resume", action="store_true", help="continue a run with an identical identity")
    common.add_argument("--require-gates", action="store_true", help="exit 3 (failed) or 4 (inconclusive)")
    parser = argparse.ArgumentParser(
        prog="train_domain_models.py",
        description="Offline training of SLAI DomainSurrogate / DomainUncertaintyModel pairs.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", parents=[common], help="generate or ingest a split dataset")
    prepare.add_argument("--source", help="approved .jsonl or .csv records to import instead of sampling")
    train = commands.add_parser("train", parents=[common], help="fit candidate models")
    train.add_argument("--model", choices=MODELS)
    train.add_argument("--surrogate", help="surrogate bundle (required for --model uncertainty)")
    commands.add_parser("evaluate", parents=[common], help="score a pair on the test split")
    commands.add_parser("benchmark", parents=[common], help="measure the gated path against the reference")
    promote = commands.add_parser("promote", parents=[common], help="explicitly approve a passing pair")
    promote.add_argument("--approver")
    promote.add_argument("--confirm-digest", help="pair digest being approved")
    promote.add_argument("--valid-days", type=int)
    promote.add_argument("--artifact-root")
    revoke = commands.add_parser("revoke", parents=[common], help="revoke an approved pair")
    revoke.add_argument("--version")
    revoke.add_argument("--reason")
    revoke.add_argument("--artifact-root")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    for name in ("source", "model", "surrogate", "approver", "confirm_digest", "valid_days",
                 "artifact_root", "version", "reason"):
        if not hasattr(args, name):
            setattr(args, name, None)
    try:
        with _quiet_reference_checks():
            outcome = COMMANDS[args.command](Invocation(args))
    except DomainBudgetError as exc:
        return _report_failure(args.command, exc, EXIT_RUNTIME)
    except DomainPromotionError as exc:
        return _report_failure(args.command, exc, EXIT_PROMOTION)
    except (DomainModelTrainingError, STEMError) as exc:
        return _report_failure(args.command, exc, EXIT_INVALID)
    except KeyboardInterrupt:
        print(dumps_pretty({"command": args.command, "error": "interrupted"}), file=sys.stderr)
        return EXIT_RUNTIME
    except Exception as exc:
        logger.error("Unexpected failure | command=%s | error=%s", args.command, type(exc).__name__)
        print(dumps_pretty({"command": args.command, "error": type(exc).__name__, "message": str(exc)[:500]}),
              file=sys.stderr)
        return EXIT_RUNTIME
    print(dumps_pretty(outcome))
    return int(outcome["exit_code"])


def _report_failure(command: str, exc: BaseException, code: int) -> int:
    context = getattr(exc, "context", None)
    payload: Dict[str, Any] = {"command": command, "error": type(exc).__name__,
                               "message": getattr(exc, "message", None) or str(exc), "exit_code": code}
    if isinstance(context, Mapping):
        payload["context"] = {str(k): v if isinstance(v, (str, int, float, bool, list, dict, type(None)))
                              else str(v) for k, v in context.items()}
    logger.warning("Command failed | command=%s | error=%s", command, type(exc).__name__)
    try:
        text = dumps_pretty(payload)
    except (TypeError, ValueError):
        payload.pop("context", None)
        text = dumps_pretty(payload)
    print(text, file=sys.stderr)
    return code


__all__ = ["EXIT_OK", "EXIT_INVALID", "EXIT_GATES_FAILED", "EXIT_INCONCLUSIVE", "EXIT_RUNTIME",
           "EXIT_PROMOTION", "COMMANDS", "build_parser", "main"]
