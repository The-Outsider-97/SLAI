"""LANTRA teacher command line: provider diagnostics, dialogue generation, tutoring, review.

Commands
--------
status            show configured providers and durable quota metrics
smoke             one tiny request per provider (verifies keys/endpoints/models)
plan              offline: taxonomy, gold counts, per-family quotas (boosted by student failures)
dialogue          write gold dialogues, then top up every family with gated + critiqued teacher dialogues
tutor FAILURES    teacher writes the reply the student SHOULD have given for each failed probe
                  (FAILURES = student_failures.jsonl from ``diagnose_lantra_response.py --probe``)
review            accept/reject a source-grounded candidate that automatic checks could not certify

Document-grounded curriculum generation remains owned by build_lantra_curriculum; this
tool only exposes the *conversation* teacher and diagnostics. It is never a trainer
or an inference router, and it shares the same durable provider ledger as the builders.
"""
from __future__ import annotations

import argparse
import json

from pathlib import Path

from src.utils.configuration import DEFAULT_CONFIG_REPOSITORY
from src.training.llm_providers import ProviderPool, providers_from_config
from src.training.supervised_llm_builder import _append_jsonl, _existing_records, _resolve_path, validate_record
from src.training.dialogue_teacher import (
    _failure_rates,
    build_dialogue_dataset,
    build_repair_dataset,
    family_quotas,
    gold_records,
    load_taxonomy,
)
from logs.logger import PrettyPrinter


def _show(title: str, payload) -> None:
    PrettyPrinter().pretty(title, payload, "info")


def _plan(pipeline: dict) -> dict:
    cfg = pipeline.get("dialogue_generation", {})
    taxonomy = load_taxonomy(cfg.get("taxonomy_path", "src/training/configs/lantra_dialogue_taxonomy.yaml"))
    total = int(cfg.get("target_examples", 3000))
    report_path = _resolve_path(cfg.get("probe_report_path", "artifacts/lantra_review/student_probe_report.json"))
    rates = _failure_rates(report_path)
    quotas = family_quotas(taxonomy, total, failure_rates=rates)
    gold = gold_records(taxonomy)
    return {
        "taxonomy_fingerprint": taxonomy.fingerprint[:16],
        "families": len(taxonomy.families),
        "gold": {split: sum(1 for r in gold if r["split"] == split) for split in ("train", "validation", "test")},
        "probes": len(taxonomy.probes()),
        "target_examples": total,
        "student_failure_rates": {k: round(v, 2) for k, v in sorted(rates.items())} or "no probe report yet",
        "quotas": quotas,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("status", "smoke", "review", "plan", "dialogue", "tutor"))
    parser.add_argument("failures", nargs="?", type=Path, help="tutor: student_failures.jsonl")
    parser.add_argument("--config", default="src/training/configs/lantra_pipeline.yaml")
    parser.add_argument("--max-calls", type=int, help="dialogue: cap provider calls for this run")
    parser.add_argument("--target", type=int, help="dialogue: override dialogue_generation.target_examples")
    parser.add_argument("--no-critic", action="store_true", help="dialogue/tutor: skip the second-provider critic")
    parser.add_argument("--candidate-id")
    parser.add_argument("--decision", choices=("accept", "reject"))
    parser.add_argument("--corrected-record", type=Path)
    parser.add_argument("--reviewer")
    args = parser.parse_args(argv)
    pipeline = dict(DEFAULT_CONFIG_REPOSITORY.load(Path(args.config))["lantra_pipeline"])
    cfg = pipeline["supervised_generation"]

    if args.command == "plan":
        _show("LANTRA DIALOGUE PLAN", _plan(pipeline))
        return 0

    if args.command in {"dialogue", "tutor"}:
        dialogue_cfg = dict(pipeline.get("dialogue_generation", {}))
        if args.target:
            dialogue_cfg["target_examples"] = args.target
        if args.no_critic:
            dialogue_cfg["critic"] = False
        pipeline["dialogue_generation"] = dialogue_cfg
        if args.command == "dialogue":
            result = build_dialogue_dataset(pipeline, max_calls=args.max_calls)
        else:
            if not args.failures:
                parser.error("tutor requires the path to student_failures.jsonl")
            result = build_repair_dataset(pipeline, args.failures)
        _show("LANTRA DIALOGUE TEACHER", {
            "output_dir": result.output_dir, "gold_records": result.gold_records, "accepted": result.accepted,
            "by_family": dict(result.accepted_by_family), "rejected": dict(result.rejected),
            "calls": result.calls, "stopped": result.stopped, "providers": list(result.providers),
        })
        return 0 if result.providers else 2

    if args.command == "review":
        if not args.candidate_id or not args.decision or not args.reviewer:
            parser.error("review requires --candidate-id, --decision and --reviewer")
        review_path = _resolve_path(cfg["review_path"])
        candidates = [json.loads(line) for line in review_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        candidate = next((row for row in candidates if row["candidate_id"] == args.candidate_id), None)
        if candidate is None:
            parser.error("candidate ID not found")
        decisions_path = review_path.with_name("decisions.jsonl")
        if decisions_path.exists():
            previous = [json.loads(line) for line in decisions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(row["candidate_id"] == args.candidate_id for row in previous):
                parser.error("candidate already reviewed; create a new explicit review revision")
        if args.decision == "accept":
            record = (json.loads(args.corrected_record.read_text(encoding="utf-8"))
                      if args.corrected_record else dict(candidate["candidate"]))
            record["split"] = "train"
            record["metadata"] = {"origin": "validated_teacher_supervision", "teacher_generated": True,
                "teacher_provider": candidate["provider"], "teacher_model": candidate["model"],
                "human_verified": True, "reviewer": args.reviewer, "validation_method": "human_review",
                "source_document_ids": [candidate["source_id"]], "dataset_version": candidate["dataset_version"]}
            record.pop("id", None)
            record = validate_record(record, source_text=candidate["source"], human_verified=True)
            state = json.loads(_resolve_path(cfg["state_path"]).read_text(encoding="utf-8"))
            if state.get("dataset_version") != candidate["dataset_version"]:
                parser.error("review belongs to a different dataset version")
            output = _resolve_path(cfg["output_dir"])
            existing, _, _ = _existing_records(output)
            if record["id"] not in existing:
                _append_jsonl(output / f"lantra_teacher_{record['task']}.jsonl", record)
        _append_jsonl(decisions_path, {"candidate_id": args.candidate_id, "decision": args.decision, "reviewer": args.reviewer})
        _show("LANTRA REVIEW", {"candidate_id": args.candidate_id, "decision": args.decision})
        return 0

    providers = providers_from_config(cfg)
    with ProviderPool(providers, state_path=_resolve_path(cfg["scheduler_state_path"]),
                      limits=cfg.get("provider_limits", {}), retry_limit=0) as pool:
        report = {"configured": [p.name for p in providers], "metrics": pool.metrics()}
        if args.command == "smoke":
            # At most one pass through eligible providers. Never print teacher content.
            outcomes = []
            for index in range(len(providers)):
                result = pool.complete(system="Return strict JSON only.",
                                       prompt=json.dumps({"instruction": "Return {\"ok\":true}", "rotation_probe": index}))
                outcomes.append({"provider": result.provider if result else None,
                                 "status": "cached" if result and result.cached else "passed" if result else "unavailable"})
            report.update(outcomes=outcomes, metrics=pool.metrics())
            report["note"] = "Successful requests verify endpoint/model/authentication; cached results are not fresh API verification."
        _show("LANTRA PROVIDERS", report)
        return 0 if providers and (args.command != "smoke" or all(r["status"] == "passed" for r in report["outcomes"])) else 2


if __name__ == "__main__":
    raise SystemExit(main())
