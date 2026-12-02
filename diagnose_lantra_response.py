from __future__ import annotations

"""Diagnose the LANTRA -> NLG response flow, or probe the student model against the dialogue taxonomy.

Single message:   py diagnose_lantra_response.py --message "hello"
Student probes:   py diagnose_lantra_response.py --probe
    Sends every taxonomy probe to the model alone (no NLG fallback, no history), flags degenerate replies
    and writes ``student_failures.jsonl`` (input of ``lantra_teacher.py tutor``) and
    ``student_probe_report.json`` (per-family failure rates that boost the teacher's quotas).
"""
import argparse
import json

from pathlib import Path

from src.agents.language.lantra_runtime import LantraRuntime
from src.agents.language.nlg_engine import NLGEngine
from src.agents.language.utils.linguistic_frame import LinguisticFrame, SpeechActType
from src.training.dialogue_teacher import load_taxonomy
from src.utils.helpers.response_quality import degenerate_reasons, generation_health, normalize


def run_probes(runtime: LantraRuntime, taxonomy_path: str, out_dir: Path, limit: int) -> int:
    probes = load_taxonomy(taxonomy_path).probes("all")
    if limit > 0:
        probes = probes[:limit]
    rows = []
    for family, prompt in probes:
        reply = runtime.dialogue([{"role": "user", "content": prompt}]).text
        rows.append({"family": family, "prompt": prompt, "reply": reply})

    # A reply given to several different prompts is canned, even if each copy looks fine in isolation.
    counts: dict = {}
    for row in rows:
        counts.setdefault(normalize(row["reply"]), set()).add(row["prompt"])
    failures = []
    families: dict = {}
    for row in rows:
        reasons = degenerate_reasons(row["reply"], user_text=row["prompt"])
        if len(counts.get(normalize(row["reply"]), ())) >= 3 and "canned_reply" not in reasons:
            reasons.append("canned_reply")
        stats = families.setdefault(row["family"], {"probes": 0, "failures": 0})
        stats["probes"] += 1
        if reasons:
            stats["failures"] += 1
            failures.append({
                "family": row["family"],
                "history": [{"role": "user", "content": row["prompt"]}],
                "student_output": row["reply"],
                "reasons": reasons,
            })
    health = generation_health([r["prompt"] for r in rows], [r["reply"] for r in rows])
    out_dir.mkdir(parents=True, exist_ok=True)
    failures_path = out_dir / "student_failures.jsonl"
    failures_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in failures), encoding="utf-8")
    report_path = out_dir / "student_probe_report.json"
    report_path.write_text(json.dumps({
        "checkpoint": runtime.checkpoint_path,
        "probes": len(rows),
        "failures": len(failures),
        "health": health,
        "families": families,
        "samples": rows[:20],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "checkpoint": runtime.checkpoint_path,
        "probes": len(rows),
        "failures": len(failures),
        "health_penalty": health.get("penalty"),
        "unique_ratio": health.get("unique_ratio"),
        "failures_file": str(failures_path),
        "report_file": str(report_path),
        "first_samples": rows[:5],
    }, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose LANTRA -> NLG response flow.")
    parser.add_argument("--message")
    parser.add_argument("--probe", action="store_true", help="Run every taxonomy probe through the model alone.")
    parser.add_argument("--taxonomy", default="src/training/configs/lantra_dialogue_taxonomy.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/lantra_review"))
    parser.add_argument("--limit", type=int, default=0, help="Probe at most N prompts (0 = all).")
    args = parser.parse_args()

    runtime = LantraRuntime()
    if args.probe:
        return run_probes(runtime, args.taxonomy, args.out_dir, args.limit)
    if not args.message:
        parser.error("--message is required unless --probe is given")
    message = args.message.strip()
    nlg = NLGEngine()

    encoded = runtime.tokenizer.encode(message, add_special_tokens=True)
    decoded = runtime.tokenizer.decode(
        encoded["input_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    ).strip()
    print(f"TOKENIZER ROUNDTRIP: {decoded!r}")

    intent = nlg._match_intent_by_trigger(message)
    frame = LinguisticFrame(
        intent=intent,
        entities={},
        sentiment=0.0,
        modality="epistemic",
        confidence=1.0,
        act_type=SpeechActType.ASSERTIVE,
        propositional_content=message,
    )

    context = {
        "history": [{"role": "user", "content": message}],
        "summary": "",
        "relevant_context": message,
        "slots": {},
        "environment": {},
        "unresolved_issues": [],
    }

    candidate = runtime.nlg_generate("", frame, context).strip()
    relevance = None

    if candidate:
        try:
            ranked = runtime.rerank(message, [candidate], top_k=1)
            if ranked.candidates:
                relevance = float(ranked.candidates[0].score)
        except Exception:
            pass

    result = nlg.generate_detailed(
        frame,
        context=context,
        neural_candidate=candidate or None,
        neural_relevance=relevance,
    )

    print(json.dumps({
        "mode": result.generation_mode,
        "fallback_used": result.fallback_used,
        "response": result.text,
        "lantra_candidate": candidate,
        "lantra_relevance": relevance,
        "issues": [
            issue.to_dict() if hasattr(issue, "to_dict") else str(issue)
            for issue in result.issues
        ],
        "attempts": [attempt.to_dict() for attempt in result.attempts],
        "model_calls": 1,
    }, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
