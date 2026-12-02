"""SLAI Language Transformer (LANTRA) multi-task trainer.

This is a real staged training entry point for SLAI's existing LanguageTransformer
and LanguageTokenizer. It does not define a parallel transformer implementation.

Training stages
---------------
0. BPE bootstrap      - load SLAI's configured BPE tokenizer/vocabulary
1. GloVe bootstrap    - initialize token embeddings and distill static semantics
2A. Denoising         - ordinary raw denoising + knowledge-aware reconstruction
2B. Retrieval         - embedding/reranking with Knowledge hard negatives
2C. Reasoning         - validated factual/reasoning curriculum
2D. Perception        - optional frozen offline filtering/alignment metadata
3. Supervised tune    - real non-synthetic seven-task specialization

Supported objectives
--------------------
1. generation      - sequence-to-sequence conditional generation
2. classification  - text-to-text label generation
3. translation     - source-language to target-language generation
4. summarization   - document to summary generation
5. dialogue        - dialogue context to assistant response generation
6. embedding       - trainable encoder triplet objective
7. reranking       - query/document pairwise ranking objective

Dependency boundary
-------------------
This file imports only Python standard-library modules and SLAI modules.  It does
not directly import torch, numpy, pandas, sklearn, transformers, datasets, or any
other third-party library.  SLAI's LanguageTransformer/LanguageTokenizer already
use PyTorch (and the tokenizer currently uses ``regex``) internally; those are
therefore transitive SLAI runtime dependencies and cannot be removed here without
replacing SLAI's current language subsystem itself.

Default invocation
------------------
    py -m train_lantra

No subcommand is required. Interval recovery checkpoints are saved every 1000
optimizer steps by default (configurable with ``--checkpoint-every-steps``). The
trainer also auto-resumes the most recent LANTRA checkpoint, records a persistent
continual-training state, skips already-consumed ``data/library`` files, and uses
the freshest ``analyze_lantra_library.py`` JSON/YAML recommendation when available.
By default the trainer discovers supervised data from:
    data/processed/lantra/
    data/raw/lantra/
    data/lantra_training.jsonl
    data/language_training.jsonl

and raw/document pretraining corpora from:
    data/library/                 (TXT/MD/HTML/DOCX/EPUB/PDF/JSON/JSONL)
    data/raw/lantra_corpus/
    data/raw/language_corpus/
    data/raw/language/
    data/lantra_corpus/
    data/language_corpus/

or from ``SLAI_LANTRA_DATA``. Supervised data is optional: when it is absent,
the trainer can still perform genuine GloVe semantic bootstrap training and, when
raw text is available, self-supervised denoising pretraining. No task-labelled
examples are fabricated.

JSONL task schema
-----------------
Each line must be a JSON object with ``task`` and the fields below.  ``id`` and
``split`` (train|validation|test) are optional.

Generation:
    {"task":"generation", "input":"prompt", "target":"completion"}
Classification:
    {"task":"classification", "input":"text", "label":"class_name"}
Translation:
    {"task":"translation", "source":"...", "target":"...",
     "source_language":"en", "target_language":"nl"}
Summarization:
    {"task":"summarization", "input":"document", "target":"summary"}
Dialogue:
    {"task":"dialogue",
     "history":[{"role":"user","content":"..."}],
     "target":"assistant reply"}
Embedding:
    {"task":"embedding", "anchor":"...", "positive":"...", "negative":"..."}
Reranking:
    {"task":"reranking", "query":"...", "positive":"...", "negative":"..."}

The model checkpoint is a native LanguageTransformer checkpoint produced by
``LanguageTransformer.save_language_model`` and can therefore be reloaded by
SLAI through ``LanguageTransformer.load_language_model``.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import importlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import traceback

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from src.agents.language.modules.language_tokenizer import LanguageTokenizer
from src.agents.language.modules.language_transformer import LanguageTransformer
from src.training.lantra_phase_scheduler import *
from src.training import lantra_objectives as objectives
from src.utils.helpers.response_quality import generation_health
from src.training.lantra_resume import load_optimizer_resume_state, select_resume_checkpoint, summarize_checkpoint
from src.training.enrichment_contracts import assign_corpus_document_splits
from src.training.corpus_dedup import find_leaking_segments
from src.training.lantra_corpus import (  # single source of truth for raw corpus I/O (torch-free)
    DEFAULT_RAW_TEXT_CANDIDATES,  # noqa: F401  (re-exported for callers of train_lantra)
    RAW_TEXT_EXTENSIONS,  # noqa: F401
    BoundedSegmentSelector,
    discover_raw_text_files,
    extract_raw_documents,
    normalize_document_text,
    normalized_text_hash,
    segment_raw_document,
    sha256_file,
)
from logs.logger import PrettyPrinter, configure_logging, get_logger


LOGGER = get_logger("LANTRA Trainer")
PRINTER = PrettyPrinter()

SUPPORTED_TASKS: Tuple[str, ...] = (
    "generation",
    "classification",
    "translation",
    "summarization",
    "dialogue",
    "embedding",
    "reranking",
)
SEQ2SEQ_TASKS = frozenset({
    "generation",
    "classification",
    "translation",
    "summarization",
    "dialogue",
})
PAIRWISE_TASKS = frozenset({"embedding", "reranking"})
VALID_SPLITS = frozenset({"train", "validation", "test"})
DEFAULT_DATA_CANDIDATES: Tuple[str, ...] = (
    "data/processed/lantra",
    "data/raw/lantra",
    "data/lantra_training.jsonl",
    "data/language_training.jsonl",
)
DEFAULT_OUTPUT_DIR = "src/agents/language/checkpoints/lantra"
DEFAULT_REPORT_DIR = "src/agents/language/artifacts/training/lantra"
DEFAULT_CONTINUAL_STATE = "src/agents/language/checkpoints/lantra/lantra_continual_state.json"
DEFAULT_LIBRARY_ANALYSIS_CANDIDATES: Tuple[str, ...] = (
    "lantra_library_analysis.json",
    "lantra_recommended_config.yaml",
    "data/processed/lantra/lantra_library_analysis.json",
    "data/processed/lantra/lantra_recommended_config.yaml",
    "src/agents/language/artifacts/training/lantra/library_analysis/lantra_library_analysis.json",
    "src/agents/language/artifacts/training/lantra/library_analysis/lantra_recommended_config.yaml",
    "data/lantra_library_analysis.json",
)
DEFAULT_GLOVE_CANDIDATES: Tuple[str, ...] = (
    "data/embeddings/glove.6B.200d.json",
    "data/embeddings/glove.6B.100d.json",
    "data/embeddings/glove.6B.300d.json",
)

# JSON files that describe a corpus rather than contain supervised examples.
# These are deliberately excluded during supervised dataset discovery, while
# iter_json_records() also performs structural validation as a second line of
# defence for previously unseen metadata filenames.
SUPERVISED_METADATA_JSON_NAMES = frozenset({
    "manifest.json",
    "dataset_manifest.json",
    "metadata.json",
    "provenance.json",
    "stats.json",
    "statistics.json",
    "report.json",
    "summary.json",
})

OBJECTIVE_CONTRACT: Dict[str, Any] = {
    "generation": {"mode": "seq2seq", "source_prefix": "task: generation\nprompt:", "target": "completion"},
    "classification": {"mode": "seq2seq", "source_prefix": "task: classification\ntext:", "target": "label text"},
    "translation": {"mode": "seq2seq", "source_prefix": "task: translation", "target": "translated text"},
    "summarization": {"mode": "seq2seq", "source_prefix": "task: summarization\ndocument:", "target": "summary"},
    "dialogue": {"mode": "seq2seq", "source_prefix": "task: dialogue\nconversation:", "target": "assistant response"},
    "embedding": {
        "mode": "triplet_cosine_margin",
        "text_prefix": "task: embedding\ntext:",
        "inference": "mean-pool encoder memory over non-padding tokens, then L2-normalize",
    },
    "reranking": {
        "mode": "pairwise_cosine_margin",
        "query_prefix": "task: reranking\nquery:",
        "document_prefix": "task: reranking\ndocument:",
        "inference": "rank candidate documents by cosine(query_embedding, document_embedding)",
    },
}


class LantraTrainingError(RuntimeError):
    """Raised for an actionable LANTRA training/configuration failure."""


@dataclass(frozen=True)
class TrainingExample:
    example_id: str
    task: str
    split: Optional[str]
    source: Optional[str] = None
    target: Optional[str] = None
    anchor: Optional[str] = None
    positive: Optional[str] = None
    negative: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    provenance: str = ""

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "id": self.example_id,
            "task": self.task,
            "split": self.split,
            "source": self.source,
            "target": self.target,
            "anchor": self.anchor,
            "positive": self.positive,
            "negative": self.negative,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class DatasetSplit:
    train: Tuple[TrainingExample, ...]
    validation: Tuple[TrainingExample, ...]
    test: Tuple[TrainingExample, ...]
    files: Tuple[str, ...]
    fingerprint: str
    duplicate_count: int

    def counts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        for name, records in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            by_task = collections.Counter(item.task for item in records)
            payload[name] = {
                "total": len(records),
                "tasks": {task: int(by_task.get(task, 0)) for task in SUPPORTED_TASKS},
            }
        return payload


@dataclass(frozen=True)
class TrainerConfig:
    data_paths: Tuple[str, ...]
    raw_text_paths: Tuple[str, ...]
    glove_path: Optional[str]
    output_dir: str
    report_dir: str
    epochs: int
    gradient_accumulation: int
    learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    weight_decay: float
    clip_grad: float
    label_smoothing: float
    source_max_length: int
    target_max_length: int
    embedding_max_length: int
    raw_max_length: int
    validation_fraction: float
    test_fraction: float
    patience: int
    min_delta: float
    seed: int
    device: str
    embedding_margin: float
    reranking_margin: float
    max_eval_records: int
    generation_eval_records: int
    log_every: int
    checkpoint_every_steps: int
    min_task_samples: int
    balance_tasks: bool
    retrain_tokenizer: bool
    tokenizer_vocab_size: int
    tokenizer_min_frequency: int
    init_from: Optional[str]
    require_all_supervised_tasks: bool
    curriculum_enabled: bool
    curriculum_2a_epochs: int
    curriculum_2b_epochs: int
    curriculum_2c_epochs: int
    curriculum_min_task_samples: int
    glove_bootstrap: bool
    glove_epochs: int
    glove_batch_size: int
    glove_max_tokens: int
    glove_learning_rate: float
    raw_pretrain_epochs: int
    raw_segments_per_epoch: int
    raw_max_segments: int
    raw_validation_fraction: float
    raw_test_fraction: float
    raw_corruption_probability: float
    raw_min_chars: int
    raw_chunk_chars: int
    library_analysis_path: Optional[str]
    recommended_model_overrides: Dict[str, Any]
    recommended_profile: Dict[str, Any]
    continual_state_path: str
    auto_resume: bool
    incremental_library: bool
    # ---- throughput / numerics
    batch_size: int = 16
    max_batch_tokens: int = 6144
    amp: str = "auto"
    # ---- learning-rate policy per stage
    supervised_learning_rate: float = 2e-4
    supervised_min_learning_rate: float = 2e-6
    pretrain_stage_lr_scale: float = 0.5
    # ---- raw pretraining objectives
    raw_objective_mix: str = objectives.DEFAULT_OBJECTIVE_MIX
    # ---- checkpoint selection by generation health
    health_weight: float = 0.5
    health_max_penalty: float = 0.25
    health_probe_limit: int = 64
    # ---- data hygiene / curriculum
    rehearsal_examples: int = 2000
    dialogue_duplicate_cap: int = 12
    difficulty_warmup_epochs: int = 2
    # ---- decoding constraints used for evaluation and health probes
    generation_repetition_penalty: float = 1.15
    generation_no_repeat_ngram: int = 3
    # ---- tokenizer vocabulary override (same BPE merges, different token table)
    tokenizer_vocab_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class EpochStats:
    weighted_loss_sum: float = 0.0
    raw_loss_sum: float = 0.0
    examples: int = 0
    optimizer_steps: int = 0
    task_loss_sum: Dict[str, float] = field(default_factory=lambda: collections.defaultdict(float))
    task_count: Dict[str, int] = field(default_factory=lambda: collections.defaultdict(int))
    pairwise_correct: Dict[str, int] = field(default_factory=lambda: collections.defaultdict(int))
    pairwise_total: Dict[str, int] = field(default_factory=lambda: collections.defaultdict(int))
    grad_norm_sum: float = 0.0

    def add_loss(self, task: str, raw_loss: float, weighted_loss: float) -> None:
        self.raw_loss_sum += raw_loss
        self.weighted_loss_sum += weighted_loss
        self.examples += 1
        self.task_loss_sum[task] += raw_loss
        self.task_count[task] += 1

    def add_pairwise(self, task: str, correct: bool) -> None:
        self.pairwise_total[task] += 1
        if correct:
            self.pairwise_correct[task] += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "examples": self.examples,
            "optimizer_steps": self.optimizer_steps,
            "mean_raw_loss": self.raw_loss_sum / max(1, self.examples),
            "mean_weighted_loss": self.weighted_loss_sum / max(1, self.examples),
            "mean_gradient_norm": self.grad_norm_sum / max(1, self.optimizer_steps),
            "tasks": {
                task: {
                    "examples": int(self.task_count.get(task, 0)),
                    "mean_loss": (
                        self.task_loss_sum.get(task, 0.0) / max(1, self.task_count.get(task, 0))
                    ),
                    "pairwise_accuracy": (
                        self.pairwise_correct.get(task, 0) / max(1, self.pairwise_total.get(task, 0))
                        if self.pairwise_total.get(task, 0)
                        else None
                    ),
                }
                for task in SUPPORTED_TASKS
            },
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def safe_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def stable_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_payload(value: Any) -> str:
    return hashlib.sha256(stable_json_bytes(value)).hexdigest()


def atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)



def load_json_mapping(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise LantraTrainingError(f"Failed to read JSON file {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise LantraTrainingError(f"JSON file {path} must contain a top-level object.")
    return dict(payload)


def resolve_library_analysis_path(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise LantraTrainingError(f"LANTRA library analysis file does not exist: {path}")
        return path
    candidates = [Path(value) for value in DEFAULT_LIBRARY_ANALYSIS_CANDIDATES if Path(value).is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime_ns)


def load_recommended_model_config(explicit: Optional[str]) -> Tuple[Optional[str], Dict[str, Any], Dict[str, Any]]:
    path = resolve_library_analysis_path(explicit)
    if path is None:
        LOGGER.warning(
            "No analyze_lantra_library JSON report was found. LANTRA will use language_config.yaml architecture defaults. "
            "Run analyze_lantra_library.py or pass --library-analysis PATH to make the recommendation authoritative."
        )
        return None, {}, {}

    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            yaml = importlib.import_module("yaml")
        except ImportError as exc:
            raise LantraTrainingError(
                f"Reading analyzer YAML output requires PyYAML: {path}. Install the project requirements or use the JSON analysis report."
            ) from exc
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise LantraTrainingError(f"Failed to read analyzer YAML {path}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise LantraTrainingError(f"Analyzer YAML {path} must contain a top-level object.")
        profile: Mapping[str, Any] = {}
        config: Mapping[str, Any] = payload
    else:
        payload = load_json_mapping(path)
        recommendation = payload.get("recommendation")
        if not isinstance(recommendation, Mapping):
            raise LantraTrainingError(f"Library analysis {path} has no valid 'recommendation' object.")
        raw_profile = recommendation.get("profile")
        raw_config = recommendation.get("config")
        if not isinstance(raw_profile, Mapping) or not isinstance(raw_config, Mapping):
            raise LantraTrainingError(f"Library analysis {path} is missing recommendation.profile/config.")
        profile = raw_profile
        config = raw_config

    transformer = config.get("language_transformer")
    if not isinstance(transformer, Mapping):
        raise LantraTrainingError(f"Library analysis {path} is missing recommendation.config.language_transformer.")
    base = transformer.get("base_overrides")
    if not isinstance(base, Mapping):
        raise LantraTrainingError(f"Library analysis {path} is missing language_transformer.base_overrides.")

    allowed = {
        "src_vocab_size", "tgt_vocab_size", "d_model", "nhead",
        "num_encoder_layers", "num_decoder_layers", "dim_feedforward",
        "dropout", "activation", "layer_norm_eps", "batch_first", "norm_first",
        "max_position_embeddings", "pad_token_id", "bos_token_id", "eos_token_id",
        "tie_embeddings", "tie_output_projection",
    }
    overrides = {str(key): value for key, value in base.items() if str(key) in allowed}
    if not overrides:
        raise LantraTrainingError(f"Library analysis {path} produced no usable transformer base overrides.")

    LOGGER.info(
        "Using analyze_lantra_library recommendation from %s: profile=%s estimated_parameters=%s d_model=%s layers=%s/%s",
        path,
        profile.get("name"),
        profile.get("estimated_parameters"),
        overrides.get("d_model"),
        overrides.get("num_encoder_layers"),
        overrides.get("num_decoder_layers"),
    )
    return str(path), overrides, dict(profile)


def load_continual_state(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {
            "schema": "slai.lantra.continual-state.v1",
            "processed_source_hashes": [],
            "file_cache": {},
            "last_checkpoint": None,
            "last_dataset_fingerprint": None,
            "last_run_id": None,
        }
    payload = load_json_mapping(path)
    if payload.get("schema") != "slai.lantra.continual-state.v1":
        raise LantraTrainingError(
            f"Unsupported continual-training state schema in {path}: {payload.get('schema')!r}"
        )
    payload.setdefault("processed_source_hashes", [])
    payload.setdefault("file_cache", {})
    return payload


def save_continual_state(path: Path, state: Mapping[str, Any]) -> None:
    payload = dict(state)
    payload["schema"] = "slai.lantra.continual-state.v1"
    payload["updated_at"] = utc_now()
    atomic_json_write(path, payload)


def _load_checkpoint_payload(path: Path) -> Mapping[str, Any]:
    runtime = torch_runtime()
    try:
        try:
            payload = runtime.load(path, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            try:
                payload = runtime.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                payload = runtime.load(path, map_location="cpu")
    except Exception as exc:
        raise LantraTrainingError(
            f"Failed to inspect LANTRA checkpoint {path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise LantraTrainingError(f"LANTRA checkpoint {path} does not contain a mapping payload.")
    return payload


def discover_resume_checkpoint(
    output_dir: Path,
    state: Mapping[str, Any],
    config: Optional["TrainerConfig"] = None,
) -> Optional[Path]:
    expected = config.recommended_model_overrides if config is not None else {}
    summary, inspected = select_resume_checkpoint(
        output_dir,
        continual_state=state,
        loader=_load_checkpoint_payload,
        expected_base_config=expected,
    )
    for item in inspected:
        LOGGER.debug("LANTRA resume candidate: %s", item)
    if summary is None:
        return None
    LOGGER.info(
        "Metadata-selected LANTRA checkpoint: %s | stage=%s status=%s epoch=%d step=%d optimizer=%s",
        summary.path,
        summary.stage or "unknown",
        summary.status or "unknown",
        summary.epoch,
        summary.global_optimizer_step,
        summary.has_optimizer_state,
    )
    return summary.path


def inventory_raw_files(
    files: Sequence[Path],
    state: Mapping[str, Any],
) -> Tuple[List[Path], Dict[str, Dict[str, Any]], set[str]]:
    """Hash only changed files and return files not yet consumed by continual training."""
    processed = {str(value) for value in state.get("processed_source_hashes", []) if value}
    raw_cache = state.get("file_cache", {})
    cache = dict(raw_cache) if isinstance(raw_cache, Mapping) else {}
    refreshed: Dict[str, Dict[str, Any]] = {}
    new_files: List[Path] = []

    for path in files:
        try:
            stat = path.stat()
        except OSError as exc:
            LOGGER.warning("Could not stat raw corpus file %s: %s", path, exc)
            continue
        key = str(path.resolve())
        previous = cache.get(key)
        digest: Optional[str] = None
        if isinstance(previous, Mapping):
            if (
                int(previous.get("size", -1)) == int(stat.st_size)
                and int(previous.get("mtime_ns", -1)) == int(stat.st_mtime_ns)
                and isinstance(previous.get("sha256"), str)
            ):
                digest = str(previous["sha256"])
        if digest is None:
            try:
                digest = sha256_file(path)
            except OSError as exc:
                LOGGER.warning("Could not hash raw corpus file %s: %s", path, exc)
                continue

        refreshed[key] = {
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sha256": digest,
        }
        if digest not in processed:
            new_files.append(path)

    return new_files, refreshed, processed


def successful_corpus_source_hashes(corpus: "RawCorpus") -> set[str]:
    return {
        document.source_sha256
        for document in corpus.documents
        if int(document.segment_count) > 0
    }


RECOMMENDED_ARCHITECTURE_KEYS: Tuple[str, ...] = (
    "src_vocab_size", "tgt_vocab_size", "d_model", "nhead",
    "num_encoder_layers", "num_decoder_layers", "dim_feedforward",
    "max_position_embeddings", "batch_first", "norm_first",
)


def _architecture_mismatches(
    actual_config: Mapping[str, Any],
    recommended_overrides: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Return architecture differences without constructing a model."""

    mismatches: Dict[str, Dict[str, Any]] = {}
    for key in RECOMMENDED_ARCHITECTURE_KEYS:
        if key not in recommended_overrides or key not in actual_config:
            continue
        recommended = recommended_overrides[key]
        actual = actual_config[key]

        # Positional capacity is a minimum requirement, not an exact-shape
        # requirement. A model that supports more positions than recommended
        # remains compatible with the analyzer recommendation.
        if key == "max_position_embeddings":
            try:
                if int(actual) < int(recommended):
                    mismatches[key] = {"checkpoint": actual, "recommended": recommended}
            except (TypeError, ValueError):
                if actual != recommended:
                    mismatches[key] = {"checkpoint": actual, "recommended": recommended}
            continue

        if actual != recommended:
            mismatches[key] = {"checkpoint": actual, "recommended": recommended}
    return mismatches


def _checkpoint_base_config(path: Path) -> Dict[str, Any]:
    """Read native LanguageTransformer architecture metadata for compatibility checks."""

    checkpoint = _load_checkpoint_payload(path)
    base_config = checkpoint.get("base_config")
    if not isinstance(base_config, Mapping):
        raise LantraTrainingError(
            f"LANTRA resume checkpoint {path} is missing native LanguageTransformer base_config metadata."
        )
    return dict(base_config)


def checkpoint_recommendation_mismatches(
    path: Path,
    config: "TrainerConfig",
) -> Dict[str, Dict[str, Any]]:
    """Compare a candidate auto-resume checkpoint with the authoritative analyzer profile."""

    if not config.recommended_model_overrides:
        return {}
    return _architecture_mismatches(
        _checkpoint_base_config(path),
        config.recommended_model_overrides,
    )


def _restore_stage_optimizer(
    checkpoint_path: Optional[Path],
    optimizer: Any,
    *,
    expected_stage: str,
    dataset_fingerprint: str = "",
    corpus_fingerprint: str = "",
) -> Optional[Dict[str, Any]]:
    if checkpoint_path is None or not checkpoint_path.is_file():
        return None
    payload = _load_checkpoint_payload(checkpoint_path)
    resume = load_optimizer_resume_state(
        payload,
        expected_stage=expected_stage,
        dataset_fingerprint=dataset_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
    )
    if resume is None:
        metadata = payload.get("metadata", {})
        stage = str(metadata.get("stage") or metadata.get("phase") or "")
        if stage == expected_stage or (expected_stage == "raw_text_denoising_pretraining" and stage.startswith(expected_stage)):
            raise LantraTrainingError("Checkpoint stage matches but dataset/optimizer resume contract does not. Use --weights-only for an intentional new training run.")
        return None
    try:
        optimizer.load_state_dict(resume["optimizer_state_dict"])
    except Exception as exc:
        raise LantraTrainingError(
            f"Checkpoint {checkpoint_path} has incompatible optimizer state for {expected_stage}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    LOGGER.info(
        "Restored LANTRA optimizer state from %s for stage=%s epoch=%d step=%d",
        checkpoint_path,
        expected_stage,
        int(resume.get("epoch", 0)),
        int(resume.get("global_optimizer_step", 0)),
    )
    return dict(resume)

def _reset_continual_state_for_fresh_architecture(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Retain the file-hash cache but clear model-specific continual-training progress."""

    reset = dict(state)
    reset["processed_source_hashes"] = []
    reset["last_checkpoint"] = None
    reset["last_dataset_fingerprint"] = None
    reset["last_raw_corpus_fingerprint"] = None
    reset["last_run_id"] = None
    reset.pop("migration_baseline_created_at", None)
    reset.pop("migration_baseline_checkpoint", None)
    return reset


def validate_recommended_architecture(model: LanguageTransformer, config: "TrainerConfig") -> None:
    if not config.recommended_model_overrides:
        return
    actual_config = {
        key: getattr(model.config, key)
        for key in RECOMMENDED_ARCHITECTURE_KEYS
        if hasattr(model.config, key)
    }
    mismatches = _architecture_mismatches(actual_config, config.recommended_model_overrides)
    if mismatches:
        raise LantraTrainingError(
            "The explicitly selected resume checkpoint architecture does not match "
            "analyze_lantra_library's recommended profile. "
            f"Mismatches: {mismatches}. Architecture cannot be resized safely during continual training; "
            "use a compatible --init-from checkpoint or start without --init-from."
        )


def require_text(value: Any, field_name: str, *, max_chars: int = 500_000) -> str:
    if not isinstance(value, str):
        raise LantraTrainingError(f"Field '{field_name}' must be a string, got {type(value).__name__}.")
    text = value.strip()
    if not text:
        raise LantraTrainingError(f"Field '{field_name}' cannot be empty.")
    if len(text) > max_chars:
        raise LantraTrainingError(f"Field '{field_name}' contains {len(text)} characters, exceeding the safety limit {max_chars}.")
    return text


def first_text(record: Mapping[str, Any], names: Sequence[str], field_name: str) -> str:
    for name in names:
        value = record.get(name)
        if isinstance(value, str) and value.strip():
            return require_text(value, name)
    raise LantraTrainingError(f"Missing required text for '{field_name}'. Accepted keys: {', '.join(names)}.")


def normalize_task(value: Any) -> str:
    task = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "classify": "classification",
        "classifier": "classification",
        "translate": "translation",
        "summary": "summarization",
        "summarize": "summarization",
        "chat": "dialogue",
        "conversation": "dialogue",
        "embeddings": "embedding",
        "embed": "embedding",
        "rerank": "reranking",
        "ranking": "reranking",
    }
    task = aliases.get(task, task)
    if task not in SUPPORTED_TASKS:
        raise LantraTrainingError(
            f"Unsupported task {value!r}. Supported tasks: {', '.join(SUPPORTED_TASKS)}."
        )
    return task


def normalize_split(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    split = str(value).strip().lower()
    aliases = {"val": "validation", "valid": "validation", "dev": "validation"}
    split = aliases.get(split, split)
    if split not in VALID_SPLITS:
        raise LantraTrainingError(f"Unsupported split {value!r}; expected train, validation, or test.")
    return split


def format_dialogue_history(value: Any) -> str:
    if isinstance(value, str):
        return require_text(value, "history")
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise LantraTrainingError("Dialogue 'history' must be a string or a sequence of role/content objects.")
    turns: List[str] = []
    for index, turn in enumerate(value):
        if not isinstance(turn, Mapping):
            raise LantraTrainingError(f"Dialogue history item {index} must be an object.")
        role = str(turn.get("role", "unknown")).strip().lower() or "unknown"
        content = first_text(turn, ("content", "text", "message"), f"history[{index}].content")
        turns.append(f"{role}: {content}")
    if not turns:
        raise LantraTrainingError("Dialogue history cannot be empty.")
    return "\n".join(turns)


def normalize_record(record: Mapping[str, Any], provenance: str, line_number: int) -> TrainingExample:
    candidate_metadata = record.get("metadata", {})
    if isinstance(candidate_metadata, Mapping) and candidate_metadata.get("validation_status") in {"pending", "rejected"}:
        raise LantraTrainingError("Unvalidated teacher candidate cannot enter training.")
    task = normalize_task(record.get("task"))
    split = normalize_split(record.get("split"))
    metadata = record.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise LantraTrainingError(f"metadata must be an object at {provenance}:{line_number}.")
    normalized_metadata: Dict[str, Any] = dict(metadata)

    source: Optional[str] = None
    target: Optional[str] = None
    anchor: Optional[str] = None
    positive: Optional[str] = None
    negative: Optional[str] = None

    if task == "generation":
        source = first_text(record, ("input", "prompt", "source", "text"), "generation input")
        target = first_text(record, ("target", "output", "completion", "response"), "generation target")
    elif task == "classification":
        source = first_text(record, ("input", "text", "source"), "classification input")
        target = first_text(record, ("label", "target", "class"), "classification label")
    elif task == "translation":
        source = first_text(record, ("source", "input", "text"), "translation source")
        target = first_text(record, ("target", "translation", "output"), "translation target")
        for key in ("source_language", "target_language"):
            if record.get(key) not in (None, ""):
                normalized_metadata[key] = str(record[key]).strip()
    elif task == "summarization":
        source = first_text(record, ("input", "document", "text", "source"), "summarization document")
        target = first_text(record, ("target", "summary", "output"), "summary target")
    elif task == "dialogue":
        if "history" in record:
            source = format_dialogue_history(record["history"])
        else:
            source = first_text(record, ("input", "context", "source", "text"), "dialogue context")
        target = first_text(record, ("target", "response", "output", "reply"), "dialogue response")
    elif task == "embedding":
        anchor = first_text(record, ("anchor", "query", "input"), "embedding anchor")
        positive = first_text(record, ("positive", "positive_text", "match"), "embedding positive")
        negative = first_text(record, ("negative", "negative_text", "non_match"), "embedding negative")
    elif task == "reranking":
        anchor = first_text(record, ("query", "anchor", "input"), "reranking query")
        positive = first_text(record, ("positive", "positive_document", "relevant"), "reranking positive document")
        negative = first_text(record, ("negative", "negative_document", "irrelevant"), "reranking negative document")

    id_value = record.get("id")
    if id_value in (None, ""):
        id_basis = {
            "task": task,
            "source": source,
            "target": target,
            "anchor": anchor,
            "positive": positive,
            "negative": negative,
        }
        example_id = sha256_payload(id_basis)[:24]
    else:
        example_id = str(id_value).strip()
        if not example_id:
            raise LantraTrainingError(f"Record id cannot be blank at {provenance}:{line_number}.")

    return TrainingExample(
        example_id=example_id,
        task=task,
        split=split,
        source=source,
        target=target,
        anchor=anchor,
        positive=positive,
        negative=negative,
        metadata=normalized_metadata,
        provenance=f"{provenance}:{line_number}",
    )


def iter_json_records(path: Path) -> Iterator[Tuple[Mapping[str, Any], int]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LantraTrainingError(
                        f"Invalid JSON at {path}:{line_number}: {exc.msg}."
                    ) from exc
                if not isinstance(item, Mapping):
                    raise LantraTrainingError(f"JSONL record at {path}:{line_number} must be an object.")
                yield item, line_number
        return

    if suffix == ".json":
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise LantraTrainingError(f"Invalid JSON in {path}: {exc.msg}.") from exc
        if isinstance(payload, Mapping):
            wrapped_records: Any = None
            wrapper_name: Optional[str] = None
            for candidate in ("records", "examples", "data"):
                if candidate in payload:
                    wrapped_records = payload[candidate]
                    wrapper_name = candidate
                    break

            if wrapper_name is not None:
                records = wrapped_records
            elif "task" in payload:
                # A single supervised training example stored as a JSON object.
                records = [payload]
            else:
                # Metadata/provenance manifests are allowed to live beside the
                # JSONL task files.  They are not training examples and must not
                # be normalized as one merely because they are JSON objects.
                LOGGER.info(
                    "Skipping non-training JSON metadata file %s: top-level object has "
                    "no 'task' and no records/examples/data collection.",
                    path,
                )
                return
        else:
            records = payload
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
            raise LantraTrainingError(f"JSON file {path} must contain a record array or a records/examples/data array.")
        for index, item in enumerate(records, 1):
            if not isinstance(item, Mapping):
                raise LantraTrainingError(f"Record {index} in {path} must be an object.")
            yield item, index
        return

    raise LantraTrainingError(f"Unsupported training data extension: {path}")


def _is_excluded_data_path(item: Path, root: Path) -> bool:
    """Skip hidden directories, caches and smoke-test outputs when walking a data directory."""
    try:
        parts = item.relative_to(root).parts[:-1]
    except ValueError:
        parts = item.parts[:-1]
    return any(part.startswith(".") or part == "__pycache__" or "smoke" in part.lower() for part in parts)


def discover_data_files(configured_paths: Sequence[str]) -> List[Path]:
    """Discover optional supervised JSON/JSONL data.

    Absence is not an error because LANTRA can bootstrap from GloVe and/or raw
    text before supervised specialization is available.
    """
    paths: List[Path] = []
    if configured_paths:
        candidates = [Path(value) for value in configured_paths]
    else:
        env_path = os.getenv("SLAI_LANTRA_DATA", "").strip()
        candidates = [Path(env_path)] if env_path else [Path(value) for value in DEFAULT_DATA_CANDIDATES]

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.is_file():
            discovered = (
                [candidate]
                if candidate.suffix.lower() in {".json", ".jsonl"}
                and candidate.name.lower() not in SUPERVISED_METADATA_JSON_NAMES
                else []
            )
        else:
            discovered = sorted(
                item for item in candidate.rglob("*")
                if item.is_file()
                and item.suffix.lower() in {".json", ".jsonl"}
                and item.name.lower() not in SUPERVISED_METADATA_JSON_NAMES
                and not _is_excluded_data_path(item, candidate)
            )
        for item in discovered:
            resolved = str(item.resolve())
            if resolved not in seen:
                seen.add(resolved)
                paths.append(item)
    return sorted(paths, key=lambda item: str(item))


def load_examples(paths: Sequence[Path]) -> Tuple[List[TrainingExample], int, str]:
    examples: List[TrainingExample] = []
    seen_payloads: Dict[str, TrainingExample] = {}
    duplicate_count = 0
    teacher_heldout_demoted = 0
    file_fingerprints: List[Dict[str, str]] = []

    for path in paths:
        file_fingerprints.append({"path": str(path), "sha256": sha256_file(path)})
        for raw_record, line_number in iter_json_records(path):
            try:
                example = normalize_record(raw_record, str(path), line_number)
            except LantraTrainingError as exc:
                raise LantraTrainingError(f"{exc} [source={path}:{line_number}]") from exc
            # Held-out splits must be hand-written or source-document based, never teacher-generated.
            # A teacher record that carries an explicit validation/test split is kept as training data.
            if example.split in {"validation", "test"} and example.metadata.get("teacher_generated"):
                example = dataclasses.replace(example, split="train")
                teacher_heldout_demoted += 1
            dedupe_key = sha256_payload({
                "task": example.task,
                "source": example.source,
                "target": example.target,
                "anchor": example.anchor,
                "positive": example.positive,
                "negative": example.negative,
            })
            previous = seen_payloads.get(dedupe_key)
            if previous is not None:
                if previous.split and example.split and previous.split != example.split:
                    raise LantraTrainingError(
                        "Exact duplicate content occurs in conflicting explicit splits: "
                        f"{previous.provenance} ({previous.split}) vs {example.provenance} ({example.split})."
                    )
                # If exactly one duplicate has an explicit split annotation, keep
                # that record so an unlabelled duplicate cannot silently override
                # the user's train/validation/test boundary by source-file order.
                if previous.split is None and example.split is not None:
                    replacement_index = examples.index(previous)
                    examples[replacement_index] = example
                    seen_payloads[dedupe_key] = example
                duplicate_count += 1
                continue
            seen_payloads[dedupe_key] = example
            examples.append(example)

    if teacher_heldout_demoted:
        LOGGER.warning(
            "LANTRA data: %d teacher-generated records carried a validation/test split and were moved to train "
            "(held-out data must not be teacher-generated).", teacher_heldout_demoted,
        )
    if not examples:
        raise LantraTrainingError("Training data files were found, but they contain no usable examples.")

    fingerprint = sha256_payload({
        "files": file_fingerprints,
        "records": [item.canonical_payload() for item in examples],
    })
    return examples, duplicate_count, fingerprint


def stable_unit_interval(text: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], "big", signed=False)
    return integer / float(2**64 - 1)


def split_examples(
    examples: Sequence[TrainingExample],
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    files: Sequence[Path],
    fingerprint: str,
    duplicate_count: int,
) -> DatasetSplit:
    if not (0.0 < validation_fraction < 0.5):
        raise LantraTrainingError("validation_fraction must be > 0 and < 0.5.")
    if not (0.0 < test_fraction < 0.5):
        raise LantraTrainingError("test_fraction must be > 0 and < 0.5.")
    if validation_fraction + test_fraction >= 0.5:
        raise LantraTrainingError("validation_fraction + test_fraction must be < 0.5.")

    train: List[TrainingExample] = []
    validation: List[TrainingExample] = []
    test: List[TrainingExample] = []
    implicit_by_task: Dict[str, List[TrainingExample]] = collections.defaultdict(list)

    for example in examples:
        if example.split == "train":
            train.append(example)
        elif example.split == "validation":
            validation.append(example)
        elif example.split == "test":
            test.append(example)
        else:
            implicit_by_task[example.task].append(example)

    # Stratify implicit records by task and guarantee held-out records whenever
    # a task has enough examples to support a meaningful three-way split.
    for task in SUPPORTED_TASKS:
        records = implicit_by_task.get(task, [])
        ordered = sorted(records, key=lambda item: stable_unit_interval(item.example_id, seed))
        n = len(ordered)
        if n == 0:
            continue
        n_test = max(1, int(round(n * test_fraction))) if n >= 5 else 0
        n_val = max(1, int(round(n * validation_fraction))) if n >= 4 else 0
        while n - n_test - n_val < 2 and (n_test > 0 or n_val > 0):
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
        test.extend(ordered[:n_test])
        validation.extend(ordered[n_test:n_test + n_val])
        train.extend(ordered[n_test + n_val:])

    train = sorted(train, key=lambda item: item.example_id)
    validation = sorted(validation, key=lambda item: item.example_id)
    test = sorted(test, key=lambda item: item.example_id)

    if not train:
        raise LantraTrainingError("No training records remain after split construction.")
    if not validation:
        raise LantraTrainingError(
            "No validation records are available. Provide explicit validation data or enough records for a split."
        )
    if not test:
        raise LantraTrainingError(
            "No test records are available. Provide explicit test data or enough records for a split."
        )

    return DatasetSplit(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
        files=tuple(str(path) for path in files),
        fingerprint=fingerprint,
        duplicate_count=duplicate_count,
    )


def validate_task_coverage(
    dataset: DatasetSplit,
    min_task_samples: int,
    *,
    require_all_tasks: bool = False,
) -> Dict[str, Any]:
    """Validate supervised coverage without inventing missing task data.

    By default, any subset of the seven tasks may be used for specialization, but
    each task that is trained must also be represented in validation and test.
    ``require_all_tasks=True`` restores strict seven-task coverage.
    """
    split_records = {
        "train": dataset.train,
        "validation": dataset.validation,
        "test": dataset.test,
    }
    split_counts = {
        name: collections.Counter(item.task for item in records)
        for name, records in split_records.items()
    }
    train_counts = split_counts["train"]
    active_tasks = [task for task in SUPPORTED_TASKS if train_counts.get(task, 0) > 0]
    if not active_tasks:
        raise LantraTrainingError("Supervised files were found but no supported task has training examples.")

    if require_all_tasks:
        missing = [task for task in SUPPORTED_TASKS if task not in active_tasks]
        if missing:
            raise LantraTrainingError(
                "--require-all-supervised-tasks is enabled, but training data is missing: "
                + ", ".join(missing)
            )

    heldout_missing: Dict[str, List[str]] = {}
    for split_name in ("validation", "test"):
        missing = [task for task in active_tasks if split_counts[split_name].get(task, 0) <= 0]
        if missing:
            heldout_missing[split_name] = missing
    if heldout_missing:
        details = "; ".join(f"{name}: {', '.join(tasks)}" for name, tasks in heldout_missing.items())
        raise LantraTrainingError(
            "Every supervised task that is trained must also have held-out validation and test examples. "
            + details
        )

    undersized = {
        task: int(train_counts.get(task, 0))
        for task in active_tasks
        if train_counts.get(task, 0) < min_task_samples
    }
    if undersized:
        detail = ", ".join(f"{task}={count}" for task, count in undersized.items())
        raise LantraTrainingError(
            f"Insufficient real supervised examples ({detail}). Minimum per active task is "
            f"{min_task_samples}. Reduce --min-task-samples only for an intentional pilot run."
        )

    return {
        "active_tasks": active_tasks,
        "missing_tasks": [task for task in SUPPORTED_TASKS if task not in active_tasks],
        "counts": {name: dict(counts) for name, counts in split_counts.items()},
    }


def tokenizer_corpus(examples: Sequence[TrainingExample]) -> List[str]:
    corpus: List[str] = []
    for item in examples:
        for value in (item.source, item.target, item.anchor, item.positive, item.negative):
            if value:
                corpus.append(value)
    return corpus


def initialize_tokenizer(
    config: TrainerConfig,
    dataset: Optional[DatasetSplit],
    raw_segments: Sequence[str],
) -> LanguageTokenizer:
    tokenizer = LanguageTokenizer()
    if config.tokenizer_vocab_path:
        if config.retrain_tokenizer:
            raise LantraTrainingError("--tokenizer-vocab cannot be combined with --retrain-tokenizer.")
        vocab_file = Path(config.tokenizer_vocab_path)
        if not vocab_file.is_file():
            raise LantraTrainingError(f"--tokenizer-vocab file does not exist: {vocab_file}")
        tokenizer._load_bpe_vocab(vocab_file)  # same loader LanguageTokenizer.load() uses
        tokenizer.src_vocab_size = len(tokenizer.vocab)
        LOGGER.info("LanguageTokenizer vocabulary replaced from %s (vocab_size=%d)", vocab_file, len(tokenizer.vocab))
    if config.retrain_tokenizer:
        corpus: List[str] = []
        if dataset is not None:
            # Validation/test remain excluded from tokenizer fitting.
            corpus.extend(tokenizer_corpus(dataset.train))
        corpus.extend(raw_segments)
        if not corpus:
            raise LantraTrainingError(
                "Tokenizer retraining requested but neither supervised training text nor raw text is available."
            )
        LOGGER.info("Retraining SLAI LanguageTokenizer on %d text segments", len(corpus))
        summary = tokenizer.train(
            corpus,
            min_freq=config.tokenizer_min_frequency,
            max_vocab_size=config.tokenizer_vocab_size,
            reset_existing=True,
        )
        artifact_dir = Path(config.report_dir) / "tokenizer"
        saved = tokenizer.save(artifact_dir, name="lantra_tokenizer")
        LOGGER.info("Tokenizer trained and saved: %s", saved)
        PRINTER.pretty(
            "TOKENIZER TRAINING",
            summary.to_dict() if hasattr(summary, "to_dict") else summary,
            "success",
        )

    if not getattr(tokenizer, "is_trained", False):
        raise LantraTrainingError(
            "SLAI LanguageTokenizer is not trained and no usable configured BPE resources were loaded. "
            "Fix language_config.yaml BPE paths or use --retrain-tokenizer with real text."
        )
    vocab_size = len(getattr(tokenizer, "vocab", {}))
    if vocab_size < 8:
        raise LantraTrainingError(f"Tokenizer vocabulary is unexpectedly small: {vocab_size}.")
    return tokenizer


def torch_runtime() -> Any:
    """Return PyTorch already loaded transitively by SLAI, without importing it here."""
    runtime = sys.modules.get("torch")
    if runtime is None:
        raise LantraTrainingError(
            "SLAI LanguageTransformer did not load its PyTorch runtime. "
            "Install SLAI's declared runtime requirements before training."
        )
    return runtime


def seed_runtime(seed: int) -> None:
    random.seed(seed)
    runtime = torch_runtime()
    runtime.manual_seed(seed)
    if getattr(runtime, "cuda", None) is not None and runtime.cuda.is_available():
        runtime.cuda.manual_seed_all(seed)
    try:
        runtime.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        try:
            runtime.use_deterministic_algorithms(True)
        except Exception as exc:
            LOGGER.warning("Could not enable deterministic PyTorch algorithms: %s", exc)
    except Exception as exc:
        LOGGER.warning("Could not enable deterministic PyTorch algorithms: %s", exc)
    try:
        cudnn = getattr(getattr(runtime, "backends", None), "cudnn", None)
        if cudnn is not None:
            cudnn.benchmark = False
            cudnn.deterministic = True
    except Exception:
        pass


def resolve_device(requested: str) -> str:
    value = requested.strip().lower()
    runtime = torch_runtime()
    if value != "auto":
        return value
    try:
        if runtime.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    try:
        mps = getattr(getattr(runtime, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def initialize_model(config: TrainerConfig, tokenizer: LanguageTokenizer, device: str) -> LanguageTransformer:
    vocab_size = len(tokenizer.vocab)
    recommended = dict(config.recommended_model_overrides)
    for vocab_key in ("src_vocab_size", "tgt_vocab_size"):
        if vocab_key in recommended and int(recommended[vocab_key]) != vocab_size:
            raise LantraTrainingError(
                f"analyze_lantra_library recommends {vocab_key}={recommended[vocab_key]}, "
                f"but the active LanguageTokenizer has vocab_size={vocab_size}. "
                "Regenerate the library analysis with the active tokenizer before training."
            )

    # Fresh models use the analyzer's architecture recommendation. Resume models
    # retain checkpoint architecture; compatibility is verified immediately after load.
    overrides: Dict[str, Any] = {} if config.init_from else recommended
    overrides.update({
        "src_vocab_size": vocab_size,
        "tgt_vocab_size": vocab_size,
        "pad_token_id": int(tokenizer.pad_token_id),
        "bos_token_id": int(tokenizer.bos_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
        "lr": config.learning_rate,
        "weight_decay": config.weight_decay,
        "clip_grad": config.clip_grad,
        "label_smoothing": config.label_smoothing,
        "batch_first": True,
    })

    if config.init_from:
        checkpoint = Path(config.init_from)
        if not checkpoint.is_file():
            raise LantraTrainingError(f"--init-from checkpoint does not exist: {checkpoint}")
        LOGGER.info("Warm-starting LanguageTransformer weights from %s", checkpoint)
        model = LanguageTransformer.load_language_model(
            checkpoint,
            device=device,
            strict=True,
            overrides=overrides,
        )
    else:
        model = LanguageTransformer(**overrides)
        model = model.to(device)

    if not bool(model.config.batch_first):
        raise LantraTrainingError(
            "LANTRA trainer requires batch_first=True because LanguageTransformer.language_forward currently "
            "constructs its automatic causal mask using tgt.size(1)."
        )
    configured_capacity = int(model.config.max_position_embeddings)
    requested_capacity = max(
        config.source_max_length,
        config.target_max_length,
        config.embedding_max_length,
        config.raw_max_length,
    )
    if requested_capacity > configured_capacity:
        raise LantraTrainingError(
            "Requested sequence length exceeds SLAI LanguageTransformer positional capacity: "
            f"requested={requested_capacity}, configured={configured_capacity}. "
            "Reduce --source-max-length/--target-max-length/--embedding-max-length or increase "
            "language_transformer.base_overrides.max_position_embeddings in language_config.yaml."
        )
    if int(model.config.src_vocab_size) != vocab_size or int(model.config.tgt_vocab_size) != vocab_size:
        raise LantraTrainingError(
            "Tokenizer/model vocabulary mismatch: "
            f"tokenizer={vocab_size}, src={model.config.src_vocab_size}, tgt={model.config.tgt_vocab_size}."
        )
    validate_recommended_architecture(model, config)
    return model



@dataclass(frozen=True)
class RawDocumentProvenance:
    document_id: str
    source_path: str
    source_type: str
    source_sha256: str
    content_sha256: str
    normalized_text_sha256: str
    title: Optional[str]
    extractor: str
    character_count: int
    split: str
    segment_count: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_path": self.source_path,
            "source_type": self.source_type,
            "source_sha256": self.source_sha256,
            "content_sha256": self.content_sha256,
            "normalized_text_sha256": self.normalized_text_sha256,
            "title": self.title,
            "extractor": self.extractor,
            "character_count": self.character_count,
            "split": self.split,
            "segment_count": self.segment_count,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RawExtractionFailure:
    source_path: str
    source_type: str
    error_type: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return dataclasses.asdict(self)


# Held-out segments whose 5-token-shingle Jaccard overlap with training text reaches this are dropped.
HELD_OUT_NEAR_DUPLICATE_THRESHOLD = 0.85


@dataclass(frozen=True)
class RawCorpus:
    train_segments: Tuple[str, ...]
    validation_segments: Tuple[str, ...]
    test_segments: Tuple[str, ...]
    files: Tuple[str, ...]
    fingerprint: str
    documents: Tuple[RawDocumentProvenance, ...] = ()
    duplicate_files_exact: int = 0
    duplicate_documents_exact: int = 0
    duplicate_documents_normalized: int = 0
    duplicate_segments: int = 0
    extraction_failures: Tuple[RawExtractionFailure, ...] = ()
    manifest_path: Optional[str] = None
    segments_before_cap: int = 0
    segment_cap_applied: bool = False
    near_duplicate_heldout_removed: Mapping[str, int] = field(default_factory=dict)

    @property
    def segments(self) -> Tuple[str, ...]:
        return self.train_segments + self.validation_segments + self.test_segments

    def to_dict(self) -> Dict[str, Any]:
        by_type = collections.Counter(document.source_type for document in self.documents)
        by_split = collections.Counter(document.split for document in self.documents)
        return {
            "documents": len(self.documents),
            "documents_by_type": dict(sorted(by_type.items())),
            "documents_by_split": {
                split: int(by_split.get(split, 0)) for split in ("train", "validation", "test")
            },
            "segments": {
                "total": len(self.segments),
                "train": len(self.train_segments),
                "validation": len(self.validation_segments),
                "test": len(self.test_segments),
            },
            "files": list(self.files),
            "fingerprint_sha256": self.fingerprint,
            "segments_before_cap": self.segments_before_cap,
            "segment_cap_applied": self.segment_cap_applied,
            "deduplication": {
                "duplicate_files_exact": self.duplicate_files_exact,
                "duplicate_documents_exact": self.duplicate_documents_exact,
                "duplicate_documents_normalized": self.duplicate_documents_normalized,
                "duplicate_segments": self.duplicate_segments,
                "near_duplicate_threshold": HELD_OUT_NEAR_DUPLICATE_THRESHOLD,
                "near_duplicate_heldout_removed": dict(self.near_duplicate_heldout_removed),
            },
            "extraction_failures": [failure.to_dict() for failure in self.extraction_failures],
            "provenance_manifest": self.manifest_path,
        }


@dataclass(frozen=True)
class _PreparedRawDocument:
    document_id: str
    source_path: str
    source_type: str
    source_sha256: str
    character_count: int
    title: Optional[str]
    extractor: str
    content_sha256: str
    normalized_text_sha256: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GloveMatch:
    token_id: int
    token: str
    glove_key: str
    vector: Tuple[float, ...]


@dataclass(frozen=True)
class GloveAsset:
    path: str
    dimension: int
    matches: Tuple[GloveMatch, ...]
    file_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "dimension": self.dimension,
            "matched_tokens": len(self.matches),
            "file_sha256": self.file_sha256,
        }


def empty_raw_corpus() -> RawCorpus:
    return RawCorpus(
        train_segments=(),
        validation_segments=(),
        test_segments=(),
        files=(),
        fingerprint=sha256_payload({"files": [], "documents": [], "segments": []}),
    )


def _assign_document_splits(
    documents: Sequence[_PreparedRawDocument],
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> Dict[str, str]:
    """Delegate document splits to the shared curriculum/raw corpus policy."""
    return assign_corpus_document_splits(
        documents,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )


def validate_curriculum_manifest_compatibility(
    supervised_files: Sequence[Path], config: TrainerConfig,
) -> None:
    """Fail early if a curriculum manifest conflicts with active raw-split settings.

    This complements—not replaces—the per-document cross-phase leakage gate.
    """
    checked: set[Path] = set()
    for data_file in supervised_files:
        if not data_file.name.startswith("phase_") or data_file.suffix != ".jsonl":
            continue
        manifest_path = data_file.parent / "manifest.json"
        if manifest_path in checked or not manifest_path.is_file():
            continue
        checked.add(manifest_path)
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise LantraTrainingError(
                f"Unreadable curriculum manifest {manifest_path}: {exc}"
            ) from exc
        settings = payload.get("config")
        if not isinstance(settings, dict):
            raise LantraTrainingError(
                f"Curriculum manifest {manifest_path} lacks its split configuration."
            )
        comparisons = {
            "seed": config.seed,
            "validation_fraction": config.raw_validation_fraction,
            "test_fraction": config.raw_test_fraction,
            "min_document_chars": config.raw_min_chars,
        }
        mismatches = [
            f"{name}: curriculum={settings.get(name)!r}, raw={expected!r}"
            for name, expected in comparisons.items()
            if settings.get(name) != expected
        ]
        if mismatches:
            raise LantraTrainingError(
                f"Incompatible LANTRA curriculum {manifest_path}: "
                + "; ".join(mismatches)
                + ". Set matching split/eligibility configuration in "
                "src/training/configs/lantra_curriculum.yaml, rebuild with "
                "py -m build_lantra_curriculum, then restart training. "
                "Do not disable source leakage validation."
            )


def load_raw_corpus(files: Sequence[Path], config: TrainerConfig) -> RawCorpus:
    """Load, deduplicate, split and cap the raw corpus with bounded memory.

    Documents are streamed through one at a time (``extract_raw_documents`` cuts very large
    text files into logical documents), segmented immediately, and offered to a
    :class:`BoundedSegmentSelector` that keeps only the ``raw_max_segments`` best-ranked unique
    segments.  Document text is never retained, so peak memory depends on the cap and on the
    largest single document part, not on the size of the library.  The result is identical to
    deduplicating every segment and truncating afterwards, because a segment's rank depends only
    on its own hash and its split only on its owning document.
    """
    prepared: List[_PreparedRawDocument] = []
    failures: List[RawExtractionFailure] = []
    accepted_files: List[str] = []
    seen_file_hashes: set[str] = set()
    seen_content_hashes: set[str] = set()
    seen_normalized_hashes: set[str] = set()
    duplicate_files_exact = 0
    duplicate_documents_exact = 0
    duplicate_documents_normalized = 0
    selector = BoundedSegmentSelector(capacity=config.raw_max_segments, seed=config.seed)

    for path in files:
        try:
            source_hash = sha256_file(path)
        except OSError as exc:
            failures.append(RawExtractionFailure(str(path), path.suffix.lower().lstrip("."), type(exc).__name__, str(exc)))
            LOGGER.warning("LANTRA corpus could not hash %s: %s", path, exc)
            continue

        if source_hash in seen_file_hashes:
            duplicate_files_exact += 1
            LOGGER.info("LANTRA corpus exact duplicate file skipped: %s", path)
            continue
        seen_file_hashes.add(source_hash)

        # Plain text is streamed; every other format is small and extracted atomically, so a
        # parser error discards the whole file exactly as before.
        extracted = extract_raw_documents(path, source_sha256=source_hash)
        if path.suffix.lower() not in {".txt", ".text"}:
            try:
                extracted = iter(list(extracted))
            except MemoryError:
                raise
            except Exception as exc:
                failures.append(RawExtractionFailure(str(path), path.suffix.lower().lstrip("."), type(exc).__name__, str(exc)))
                LOGGER.warning("LANTRA corpus extraction skipped %s: %s", path, exc)
                continue

        extracted_count = 0
        kept_count = 0
        try:
            for document in extracted:
                extracted_count += 1
                if extracted_count == 1:
                    accepted_files.append(str(path))
                normalized = normalize_document_text(document.text)
                if len(normalized) < config.raw_min_chars:
                    continue
                content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
                normalized_hash = normalized_text_hash(normalized)
                if content_hash in seen_content_hashes:
                    duplicate_documents_exact += 1
                    continue
                if normalized_hash in seen_normalized_hashes:
                    duplicate_documents_normalized += 1
                    continue
                seen_content_hashes.add(content_hash)
                seen_normalized_hashes.add(normalized_hash)
                document_id = sha256_payload({
                    "source_sha256": document.source_sha256,
                    "logical_index": document.logical_index,
                    "normalized_text_sha256": normalized_hash,
                })[:24]
                # Segments are deduplicated globally across all partitions, so repeated
                # boilerplate cannot leak from train into held-out data.  The split is attached
                # afterwards from the document assignment.
                for segment_index, segment in enumerate(segment_raw_document(
                    normalized,
                    min_chars=config.raw_min_chars,
                    chunk_chars=config.raw_chunk_chars,
                )):
                    selector.offer(segment, normalized_text_hash(segment), document_id, segment_index)
                prepared.append(_PreparedRawDocument(
                    document_id=document_id,
                    source_path=document.source_path,
                    source_type=document.source_type,
                    source_sha256=document.source_sha256,
                    character_count=len(normalized),
                    title=document.title,
                    extractor=document.extractor,
                    content_sha256=content_hash,
                    normalized_text_sha256=normalized_hash,
                    metadata=dict(document.metadata),
                ))
                kept_count += 1
        except MemoryError:
            raise
        except Exception as exc:
            failures.append(RawExtractionFailure(str(path), path.suffix.lower().lstrip("."), type(exc).__name__, str(exc)))
            LOGGER.warning("LANTRA corpus extraction stopped for %s: %s", path, exc)
            continue

        if extracted_count == 0:
            failures.append(RawExtractionFailure(
                str(path), path.suffix.lower().lstrip("."), "NoTextExtracted",
                "Document contained no extractable training text (image-only PDFs require OCR before LANTRA ingestion).",
            ))
        elif extracted_count > 1:
            LOGGER.info(
                "LANTRA corpus %s: %d logical documents (%d kept); %d unique segments so far.",
                path.name, extracted_count, kept_count, selector.unique_segments,
            )

    assignments = _assign_document_splits(
        prepared,
        validation_fraction=config.raw_validation_fraction,
        test_fraction=config.raw_test_fraction,
        seed=config.seed,
    )

    retained = selector.ranked()
    segments_before_cap = selector.unique_segments
    segment_cap_applied = selector.cap_applied
    duplicate_segments = selector.duplicate_segments

    split_segments: Dict[str, List[str]] = {"train": [], "validation": [], "test": []}
    segment_counts = collections.Counter()
    for item in retained:
        split_segments[assignments[item.document_id]].append(item.text)
        segment_counts[item.document_id] += 1

    # Exact-hash dedup above cannot catch reworded/overlapping copies of the same text, so drop
    # held-out segments that near-duplicate training text (and test segments that near-duplicate
    # validation text).  Only held-out data is removed; the training split is never reduced.
    heldout_removed: Dict[str, int] = {}
    for held_split, reference in (("validation", ("train",)), ("test", ("train", "validation"))):
        held_texts = split_segments[held_split]
        if not held_texts:
            heldout_removed[held_split] = 0
            continue
        leaking = find_leaking_segments(
            (text for name in reference for text in split_segments[name]),
            held_texts,
            threshold=HELD_OUT_NEAR_DUPLICATE_THRESHOLD,
        )
        heldout_removed[held_split] = len(leaking)
        if leaking:
            split_segments[held_split] = [text for index, text in enumerate(held_texts) if index not in leaking]
        LOGGER.info(
            "LANTRA corpus near-duplicate gate: removed %d of %d %s segments.",
            len(leaking), len(held_texts), held_split,
        )

    provenance: List[RawDocumentProvenance] = []
    for document in prepared:
        provenance.append(RawDocumentProvenance(
            document_id=document.document_id,
            source_path=document.source_path,
            source_type=document.source_type,
            source_sha256=document.source_sha256,
            content_sha256=document.content_sha256,
            normalized_text_sha256=document.normalized_text_sha256,
            title=document.title,
            extractor=document.extractor,
            character_count=document.character_count,
            split=assignments[document.document_id],
            segment_count=int(segment_counts.get(document.document_id, 0)),
            metadata=dict(document.metadata),
        ))

    fingerprint = sha256_payload({
        "files": [
            {"path": document.source_path, "source_sha256": document.source_sha256}
            for document in provenance
        ],
        "documents": [
            {
                "document_id": document.document_id,
                "normalized_text_sha256": document.normalized_text_sha256,
                "split": document.split,
                "segment_count": document.segment_count,
            }
            for document in provenance
        ],
        "segments": {
            split: [hashlib.sha256(item.encode("utf-8")).hexdigest() for item in values]
            for split, values in split_segments.items()
        },
    })

    return RawCorpus(
        train_segments=tuple(split_segments["train"]),
        validation_segments=tuple(split_segments["validation"]),
        test_segments=tuple(split_segments["test"]),
        files=tuple(accepted_files),
        fingerprint=fingerprint,
        documents=tuple(sorted(provenance, key=lambda item: item.document_id)),
        duplicate_files_exact=duplicate_files_exact,
        duplicate_documents_exact=duplicate_documents_exact,
        duplicate_documents_normalized=duplicate_documents_normalized,
        duplicate_segments=duplicate_segments,
        extraction_failures=tuple(failures),
        segments_before_cap=segments_before_cap,
        segment_cap_applied=segment_cap_applied,
        near_duplicate_heldout_removed=heldout_removed,
    )


def write_raw_corpus_manifest(corpus: RawCorpus, report_dir: Path, run_id: str) -> RawCorpus:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"lantra_corpus_manifest_{run_id}.json"
    enriched = dataclasses.replace(corpus, manifest_path=str(path))
    payload = {
        "schema": "slai.lantra.raw-corpus-manifest.v1",
        "created_at": utc_now(),
        "run_id": run_id,
        "fingerprint_sha256": enriched.fingerprint,
        "summary": enriched.to_dict(),
        "documents": [document.to_dict() for document in enriched.documents],
    }
    atomic_json_write(path, payload)
    return enriched

def _glove_dimension_from_filename(path: Path) -> Optional[int]:
    name = path.name.lower()
    for dimension in (50, 100, 200, 300, 512, 768, 1024):
        if f".{dimension}d" in name or f"_{dimension}d" in name or f"-{dimension}d" in name:
            return dimension
    return None


def discover_glove_path(config: TrainerConfig, model_dimension: int) -> Optional[Path]:
    if not config.glove_bootstrap:
        return None
    explicit = config.glove_path or os.getenv("SLAI_LANTRA_GLOVE", "").strip() or None
    if config.init_from and not explicit:
        LOGGER.info("Warm-start checkpoint supplied; skipping automatic GloVe reinitialization.")
        return None
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise LantraTrainingError(f"Configured GloVe file does not exist: {path}")
        return path

    candidates = [Path(value) for value in DEFAULT_GLOVE_CANDIDATES if Path(value).is_file()]
    if not candidates:
        return None
    compatible: List[Tuple[int, Path]] = []
    unknown: List[Path] = []
    for path in candidates:
        dim = _glove_dimension_from_filename(path)
        if dim is None:
            unknown.append(path)
        elif dim <= model_dimension:
            compatible.append((dim, path))
    if compatible:
        compatible.sort(key=lambda item: item[0], reverse=True)
        return compatible[0][1]
    return unknown[0] if unknown else None


def _glove_key_for_token(token: str, tokenizer: LanguageTokenizer) -> Optional[str]:
    value = str(token).strip()
    if not value or value in set(getattr(tokenizer, "special_tokens", [])):
        return None
    suffix = str(getattr(tokenizer, "end_of_word_suffix", "") or "")
    prefix = str(getattr(tokenizer, "continuation_prefix", "") or "")

    # GloVe is word-level. When SLAI's BPE marks end-of-word explicitly, only
    # align complete-word BPE symbols. Mapping continuation fragments such as
    # ``in`` from inside another word to the standalone GloVe word "in" would
    # inject incorrect lexical semantics.
    if suffix and bool(getattr(tokenizer, "add_end_of_word", True)):
        if not value.endswith(suffix):
            return None
        value = value[:-len(suffix)]
    elif suffix and value.endswith(suffix):
        value = value[:-len(suffix)]
    if prefix and value.startswith(prefix):
        return None
    if value.startswith("##"):
        return None

    value = value.strip().lower()
    if not value or any(ch.isspace() for ch in value):
        return None
    return value


def _coerce_vector(value: Any) -> Optional[Tuple[float, ...]]:
    if isinstance(value, Mapping):
        for key in ("vector", "embedding", "values"):
            if key in value:
                return _coerce_vector(value[key])
        return None
    if isinstance(value, str):
        parts = value.strip().split()
        if not parts:
            return None
        value = parts
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        return None
    out: List[float] = []
    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        out.append(number)
    return tuple(out) if out else None


def load_glove_asset(
    path: Path,
    tokenizer: LanguageTokenizer,
    *,
    model_dimension: int,
    max_tokens: int,
) -> GloveAsset:
    desired: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
    for token, token_id in tokenizer.vocab.items():
        key = _glove_key_for_token(token, tokenizer)
        if key:
            desired[key].append((int(token_id), str(token)))

    LOGGER.info("Loading GloVe resource %s for %d candidate lexical keys", path, len(desired))
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise LantraTrainingError(f"Failed to load GloVe JSON {path}: {exc}") from exc

    container: Any = payload
    if isinstance(payload, Mapping):
        for key in ("vectors", "embeddings", "data"):
            nested = payload.get(key)
            if isinstance(nested, Mapping) or (
                isinstance(nested, (list, tuple))
                and nested
                and isinstance(nested[0], (Mapping, list, tuple))
            ):
                container = nested
                break

    found: Dict[str, Tuple[float, ...]] = {}
    dimension: Optional[int] = None

    # Also support the common {"words": [...], "vectors": [[...], ...]}
    # representation in addition to word->vector mappings.
    paired_words = payload.get("words") if isinstance(payload, Mapping) else None
    paired_vectors = payload.get("vectors") if isinstance(payload, Mapping) else None
    if (
        isinstance(paired_words, Sequence)
        and not isinstance(paired_words, (str, bytes, bytearray))
        and isinstance(paired_vectors, Sequence)
        and not isinstance(paired_vectors, (str, bytes, bytearray))
        and len(paired_words) == len(paired_vectors)
    ):
        for word, raw_vector in zip(paired_words, paired_vectors):
            key = str(word).strip().lower()
            if key not in desired:
                continue
            vector = _coerce_vector(raw_vector)
            if vector is None:
                continue
            if dimension is None:
                dimension = len(vector)
            if len(vector) == dimension:
                found[key] = vector
    elif isinstance(container, Mapping):
        for word, raw_vector in container.items():
            key = str(word).strip().lower()
            if key not in desired:
                continue
            vector = _coerce_vector(raw_vector)
            if vector is None:
                continue
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                continue
            found[key] = vector
    elif isinstance(container, Sequence) and not isinstance(container, (str, bytes, bytearray)):
        for item in container:
            if isinstance(item, Mapping):
                word = item.get("word", item.get("token", item.get("text")))
                if not isinstance(word, str):
                    continue
                key = word.strip().lower()
                raw_vector = item
            elif (
                isinstance(item, Sequence)
                and not isinstance(item, (str, bytes, bytearray))
                and len(item) >= 2
                and isinstance(item[0], str)
            ):
                key = item[0].strip().lower()
                raw_vector = item[1:]
            else:
                continue
            if key not in desired:
                continue
            vector = _coerce_vector(raw_vector)
            if vector is None:
                continue
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                continue
            found[key] = vector
    else:
        raise LantraTrainingError(
            f"Unsupported GloVe JSON structure in {path}; expected word->vector mapping or record list."
        )

    del payload
    if not found or dimension is None:
        raise LantraTrainingError(
            f"GloVe file {path} loaded, but none of its vectors matched SLAI BPE vocabulary tokens."
        )
    if dimension > model_dimension:
        raise LantraTrainingError(
            f"GloVe dimension {dimension} exceeds LanguageTransformer d_model={model_dimension}. "
            "Use a compatible GloVe file (the repository's 200d file is compatible with d_model=256)."
        )

    matches: List[GloveMatch] = []
    for key in sorted(found):
        vector = found[key]
        for token_id, token in desired[key]:
            matches.append(GloveMatch(token_id, token, key, vector))
            if max_tokens > 0 and len(matches) >= max_tokens:
                break
        if max_tokens > 0 and len(matches) >= max_tokens:
            break
    return GloveAsset(
        path=str(path),
        dimension=dimension,
        matches=tuple(matches),
        file_sha256=sha256_file(path),
    )


def _expand_glove_vector(vector: Sequence[float], model_dimension: int) -> List[float]:
    if len(vector) > model_dimension:
        raise LantraTrainingError(
            f"Cannot losslessly place {len(vector)}d GloVe vector into {model_dimension}d model embedding."
        )
    # Zero padding preserves all original dot products, Euclidean distances in
    # the original subspace, and cosine similarity exactly.
    return [float(value) for value in vector] + [0.0] * (model_dimension - len(vector))


def initialize_embeddings_from_glove(
    model: LanguageTransformer,
    asset: GloveAsset,
) -> Dict[str, Any]:
    runtime = torch_runtime()
    dimension = int(model.config.d_model)
    copied = 0
    with runtime.no_grad():
        for match in asset.matches:
            vector = _expand_glove_vector(match.vector, dimension)
            src_row = model.src_embed.weight[match.token_id]
            tgt_row = model.tgt_embed.weight[match.token_id]
            tensor = src_row.new_tensor(vector)
            src_row.copy_(tensor)
            tgt_row.copy_(tensor)
            copied += 1
    LOGGER.info(
        "Initialized %d SLAI source/target token rows from %dd GloVe into d_model=%d",
        copied,
        asset.dimension,
        dimension,
    )
    return {
        "rows_initialized": copied,
        "glove_dimension": asset.dimension,
        "model_dimension": dimension,
        "strategy": "direct_copy" if asset.dimension == dimension else "zero_pad_geometry_preserving",
    }


def capture_training_rng() -> Dict[str, Any]:
    torch = torch_runtime()
    return {"python": random.getstate(), "torch": torch.get_rng_state().tolist(),
            "cuda": [value.tolist() for value in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}


def restore_training_rng(state: Mapping[str, Any]) -> None:
    torch = torch_runtime()
    def tuples(value):
        return tuple(tuples(item) for item in value) if isinstance(value, (list, tuple)) else value
    if state:
        random.setstate(tuples(state["python"]))
        torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8, device="cpu"))
        if state.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([torch.tensor(value, dtype=torch.uint8, device="cpu") for value in state["cuda"]])


def save_phase_checkpoint(
    model: LanguageTransformer,
    optimizer: Optional[Any],
    path: Path,
    *,
    run_id: str,
    phase: str,
    metadata: Mapping[str, Any],
) -> str:
    payload = {
        "trainer": "train_lantra",
        "run_id": run_id,
        "phase": phase,
        "rng_state": capture_training_rng(),
        "saved_at": utc_now(),
        **dict(metadata),
    }
    return model.save_language_model(path, lang_metadata=payload, optimizer=optimizer)


def semantic_bootstrap_train(
    config: TrainerConfig,
    tokenizer: LanguageTokenizer,
    model: LanguageTransformer,
    asset: GloveAsset,
    device: str,
    run_id: str,
) -> Dict[str, Any]:
    """Distill static GloVe token semantics through SLAI's trainable encoder."""
    if config.glove_epochs <= 0 or not asset.matches:
        return {"status": "skipped", "reason": "glove_epochs=0 or no matches"}

    runtime = torch_runtime()
    functional = runtime.nn.functional
    optimizer = model.configure_optimizer()
    set_optimizer_lr(optimizer, config.glove_learning_rate)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "lantra_glove_bootstrap.pt"
    history: List[Dict[str, Any]] = []
    rng = random.Random(config.seed + 101)
    matches = list(asset.matches)
    model_dimension = int(model.config.d_model)

    for epoch in range(1, config.glove_epochs + 1):
        rng.shuffle(matches)
        model.train()
        loss_sum = 0.0
        cos_sum = 0.0
        mse_sum = 0.0
        batches = 0
        for offset in range(0, len(matches), config.glove_batch_size):
            batch = matches[offset:offset + config.glove_batch_size]
            if not batch:
                continue
            ids = [
                [int(tokenizer.bos_token_id), item.token_id, int(tokenizer.eos_token_id)]
                for item in batch
            ]
            targets = [_expand_glove_vector(item.vector, model_dimension) for item in batch]
            input_ids = runtime.tensor(ids, dtype=runtime.long, device=device)
            target_tensor = runtime.tensor(targets, dtype=model.src_embed.weight.dtype, device=device)

            optimizer.zero_grad(set_to_none=True)
            memory = model.encode(input_ids)
            representation = memory[:, 1, :]
            rep_norm = functional.normalize(representation, p=2, dim=-1)
            tgt_norm = functional.normalize(target_tensor, p=2, dim=-1)
            cosine_loss = (1.0 - (rep_norm * tgt_norm).sum(dim=-1)).mean()
            mse_loss = functional.mse_loss(rep_norm, tgt_norm)
            loss = 0.80 * cosine_loss + 0.20 * mse_loss
            if not bool(runtime.isfinite(loss).all().item()):
                raise LantraTrainingError("Non-finite GloVe semantic bootstrap loss encountered.")
            loss.backward()
            grad_norm = model.clip_gradients(optimizer)
            optimizer.step()

            batches += 1
            loss_sum += float(loss.detach().cpu().item())
            cos_sum += float(cosine_loss.detach().cpu().item())
            mse_sum += float(mse_loss.detach().cpu().item())
            if config.log_every > 0 and batches % config.log_every == 0:
                LOGGER.info(
                    "GloVe bootstrap epoch=%d batch=%d/%d loss=%.6f grad_norm=%.4f",
                    epoch,
                    batches,
                    math.ceil(len(matches) / config.glove_batch_size),
                    loss_sum / batches,
                    grad_norm,
                )

        record = {
            "epoch": epoch,
            "batches": batches,
            "examples": len(matches),
            "mean_loss": loss_sum / max(1, batches),
            "mean_cosine_loss": cos_sum / max(1, batches),
            "mean_normalized_mse": mse_sum / max(1, batches),
        }
        history.append(record)
        PRINTER.pretty("LANTRA GLOVE", record, "success")

    saved = save_phase_checkpoint(
        model,
        optimizer,
        checkpoint,
        run_id=run_id,
        phase="glove_semantic_bootstrap",
        metadata={"asset": asset.to_dict(), "history": history},
    )
    return {
        "status": "completed",
        "asset": asset.to_dict(),
        "history": history,
        "checkpoint": saved,
    }


def _encode_raw_ids(tokenizer: LanguageTokenizer, text: str, max_length: int) -> List[int]:
    # The tokenizer's overloads describe several list-based return formats;
    # this call explicitly requests tensors, so keep the static type aligned
    # with the runtime contract without importing the tensor library here.
    payload: Any = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
        return_attention_mask=False,
        return_special_tokens_mask=False,
        return_offsets_mapping=False,
        return_token_metadata=False,
        return_tokens=False,
    )
    values = payload.get("input_ids")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise LantraTrainingError("LanguageTokenizer returned invalid input_ids for raw-text pretraining.")
    encoded_ids: List[int] = []
    for value in values:
        if not isinstance(value, int):
            raise LantraTrainingError("LanguageTokenizer returned non-integer input_ids for raw-text pretraining.")
        encoded_ids.append(value)
    return encoded_ids


def corrupt_token_ids(
    token_ids: Sequence[int],
    tokenizer: LanguageTokenizer,
    *,
    probability: float,
    rng: random.Random,
) -> List[int]:
    values = [int(value) for value in token_ids]
    special_ids = {
        int(getattr(tokenizer, name))
        for name in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id")
        if hasattr(tokenizer, name) and getattr(tokenizer, name) is not None
    }
    eligible = [index for index, value in enumerate(values) if value not in special_ids]
    if not eligible or probability <= 0.0:
        return values
    selected = [index for index in eligible if rng.random() < probability]
    if not selected:
        selected = [rng.choice(eligible)]

    unk_id = int(getattr(tokenizer, "unk_token_id", tokenizer.pad_token_id))
    vocab_size = max(1, len(tokenizer.vocab))
    for index in selected:
        draw = rng.random()
        if draw < 0.80:
            values[index] = unk_id
        elif draw < 0.90:
            for _ in range(10):
                candidate = rng.randrange(vocab_size)
                if candidate not in special_ids:
                    values[index] = candidate
                    break
        # final 10% intentionally remains unchanged
    return values


def raw_pair_for_text(
    tokenizer: LanguageTokenizer,
    text: str,
    config: TrainerConfig,
    rng: random.Random,
    mix: Mapping[str, float],
) -> Optional[Tuple[List[int], List[int]]]:
    """One ``(source_ids, target_ids)`` pair for a raw segment under a randomly chosen objective.

    Continuation and span infilling replace pure copy-denoising: the decoder has to produce tokens that
    are *not* visible in its encoder input, which is what a conversational decoder needs to learn.
    """
    ids = _encode_raw_ids(tokenizer, text, config.raw_max_length)
    if len(ids) < 3:
        return None
    special_ids = sorted({
        int(getattr(tokenizer, name))
        for name in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id")
        if getattr(tokenizer, name, None) is not None
    })
    return objectives.build_raw_pair(
        ids,
        objective=objectives.choose_objective(rng, mix),
        bos=int(tokenizer.bos_token_id),
        eos=int(tokenizer.eos_token_id),
        mask_id=int(getattr(tokenizer, "unk_token_id", tokenizer.pad_token_id)),
        protected=special_ids,
        rng=rng,
        corrupt=lambda sequence: corrupt_token_ids(
            sequence, tokenizer, probability=config.raw_corruption_probability, rng=rng,
        ),
    )


def raw_training_pairs(
    tokenizer: LanguageTokenizer,
    texts: Sequence[str],
    config: TrainerConfig,
    rng: random.Random,
) -> List[Tuple[List[int], List[int]]]:
    mix = objectives.parse_objective_mix(config.raw_objective_mix)
    pairs = (raw_pair_for_text(tokenizer, text, config, rng, mix) for text in texts)
    return [pair for pair in pairs if pair is not None]


def pair_micro_batches(
    pairs: Sequence[Tuple[List[int], List[int]]],
    config: TrainerConfig,
) -> List[List[Tuple[List[int], List[int]]]]:
    def longest(pair: Tuple[List[int], List[int]]) -> int:
        return max(len(pair[0]), len(pair[1]))

    return objectives.micro_batches(
        sorted(pairs, key=longest),
        max_items=config.batch_size,
        max_tokens=config.max_batch_tokens,
        length=longest,
    )


def evaluate_raw_pretraining(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    segments: Sequence[str],
    config: TrainerConfig,
    device: str,
) -> Optional[float]:
    """Mean per-example loss over a fixed, seeded set of raw pairs (identical pairs every epoch)."""
    if not segments:
        return None
    runtime = torch_runtime()
    model.eval()
    mix = objectives.parse_objective_mix(config.raw_objective_mix)
    pairs: List[Tuple[List[int], List[int]]] = []
    for text in segments[: min(len(segments), 1000)]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") ^ config.seed
        pair = raw_pair_for_text(tokenizer, text, config, random.Random(seed), mix)
        if pair is not None:
            pairs.append(pair)
    if not pairs:
        return None
    pad_id = int(tokenizer.pad_token_id)
    total = 0.0
    with runtime.no_grad():
        for micro in pair_micro_batches(pairs, config):
            batch_total = float(seq2seq_batch_losses(model, pad_id, micro, device, config).sum())
            if not math.isfinite(batch_total):
                raise LantraTrainingError("Non-finite raw validation loss.")
            total += batch_total
    return total / len(pairs)


def raw_text_pretrain(
    config: TrainerConfig,
    corpus: RawCorpus,
    tokenizer: LanguageTokenizer,
    model: LanguageTransformer,
    device: str,
    run_id: str,
    *,
    evaluate_test_split: bool = True,
    resume_checkpoint: Optional[Path] = None,
) -> Tuple[LanguageTransformer, Dict[str, Any]]:
    if config.raw_pretrain_epochs <= 0 or not corpus.train_segments:
        return model, {"status": "skipped", "reason": "no raw training segments or raw_pretrain_epochs=0"}

    runtime = torch_runtime()
    train_segments = list(corpus.train_segments)
    validation_segments = list(corpus.validation_segments)
    test_segments = list(corpus.test_segments)
    if not train_segments:
        return model, {"status": "skipped", "reason": "raw corpus produced no train segments"}

    optimizer = model.configure_optimizer()
    per_epoch_count = len(train_segments)
    # Negative means "auto": a CPU can only afford a small sample per epoch, a GPU should see everything.
    segment_budget = config.raw_segments_per_epoch
    if segment_budget < 0:
        segment_budget = 20_000 if device == "cpu" else 0
        LOGGER.info("Raw pretraining budget (auto, device=%s): %s segments per epoch.", device, segment_budget or "all")
    if segment_budget > 0:
        per_epoch_count = min(per_epoch_count, segment_budget)
    total_steps = max(
        1,
        math.ceil(per_epoch_count / config.gradient_accumulation) * config.raw_pretrain_epochs,
    )
    warmup = min(config.warmup_steps, max(1, total_steps // 10) if config.warmup_steps else 0)
    global_step = 0
    best_validation = float("inf")
    best_path = Path(config.output_dir) / "lantra_raw_pretrain_best.pt"
    latest_path = Path(config.output_dir) / "lantra_raw_pretrain_latest.pt"
    interrupted_path = Path(config.output_dir) / "lantra_raw_pretrain_interrupted.pt"
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    interval_checkpoints: List[str] = []
    rng = random.Random(config.seed + 202)
    start_epoch = 1
    raw_resume_sample = 0
    resume_state = _restore_stage_optimizer(
        resume_checkpoint,
        optimizer,
        expected_stage="raw_text_denoising_pretraining",
        corpus_fingerprint=corpus.fingerprint,
    )
    if resume_state is not None:
        resumed_epoch = int(resume_state.get("epoch", 0))
        global_step = int(resume_state.get("global_optimizer_step", 0))
        resume_meta = resume_state.get("metadata", {})
        resume_phase = str(resume_meta.get("phase", "")) if isinstance(resume_meta, Mapping) else ""
        if resume_phase.endswith("_interrupted"):
            raise LantraTrainingError("Use a completed raw interval/latest checkpoint, not a potentially partial interrupted update.")
        if resume_phase.endswith("_interval"):
            if "next_sample" not in resume_meta or "corruption_rng" not in resume_meta:
                raise LantraTrainingError("Legacy raw interval checkpoint lacks an exact cursor. Use weights-only initialization.")
            raw_resume_sample = int(resume_meta["next_sample"])
        restore_training_rng(resume_meta.get("rng_state", {}))
        if "corruption_rng" in resume_meta:
            def tuples(value):
                return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
            rng.setstate(tuples(resume_meta["corruption_rng"]))
        start_epoch = max(1, resumed_epoch if resume_phase.endswith(("_interval", "_interrupted")) else resumed_epoch + 1)
        record = resume_meta.get("record", {}) if isinstance(resume_meta, Mapping) else {}
        if isinstance(record, Mapping):
            prior_metric = record.get("validation_loss")
            if isinstance(prior_metric, (int, float)) and math.isfinite(float(prior_metric)):
                best_validation = float(prior_metric)
        LOGGER.info(
            "Resuming raw pretraining at epoch=%d global_step=%d corpus=%s",
            start_epoch, global_step, corpus.fingerprint[:16],
        )
    current_epoch = max(0, start_epoch - 1)

    try:
        for epoch in range(start_epoch, config.raw_pretrain_epochs + 1):
            current_epoch = epoch
            order = list(train_segments)
            random.Random(config.seed + 202 + epoch).shuffle(order)
            order = order[:per_epoch_count]
            model.train()
            epoch_loss = 0.0
            example_count = 0
            epoch_steps = 0
    
            raw_start = raw_resume_sample if epoch == start_epoch else 0
            if raw_start < 0 or raw_start > len(order) or (raw_start != len(order) and raw_start % config.gradient_accumulation):
                raise LantraTrainingError("Invalid raw resume cursor.")
            for group_start in range(raw_start, len(order), config.gradient_accumulation):
                group = order[group_start:group_start + config.gradient_accumulation]
                if not group:
                    continue
                optimizer.zero_grad(set_to_none=True)
                # Build one (source, target) pair per segment under the configured objective mix, then run
                # them as padded micro-batches. Each example's loss is divided by the pair count so the
                # gradient equals per-example accumulation.
                pairs = raw_training_pairs(tokenizer, group, config, rng)
                valid_in_group = len(pairs)
                scale = float(max(1, valid_in_group))
                pad_id = int(tokenizer.pad_token_id)
                for micro in pair_micro_batches(pairs, config):
                    losses = seq2seq_batch_losses(model, pad_id, micro, device, config)
                    values = [float(v) for v in losses.detach().float().cpu().tolist()]
                    if not all(math.isfinite(v) for v in values):
                        raise LantraTrainingError(f"Non-finite raw pretraining loss: {values}.")
                    (losses.sum() / scale).backward()
                    epoch_loss += sum(values)
                    example_count += len(values)
                if valid_in_group == 0:
                    optimizer.zero_grad(set_to_none=True)
                    continue
    
                global_step += 1
                lr = scheduled_learning_rate(
                    global_step,
                    total_steps,
                    peak_lr=config.learning_rate,
                    min_lr=config.min_learning_rate,
                    warmup_steps=warmup,
                )
                set_optimizer_lr(optimizer, lr)
                grad_norm = model.clip_gradients(optimizer)
                optimizer.step()
                epoch_steps += 1
    
                if (
                    config.checkpoint_every_steps > 0
                    and global_step % config.checkpoint_every_steps == 0
                ):
                    interval_path = Path(config.output_dir) / (
                        f"lantra_raw_pretrain_{run_id}_step_{global_step:08d}.pt"
                    )
                    interval_saved = save_phase_checkpoint(
                        model,
                        optimizer,
                        interval_path,
                        run_id=run_id,
                        phase="raw_text_denoising_pretraining_interval",
                        metadata={
                            "epoch": epoch,
                            "global_optimizer_step": global_step,
                            "total_optimizer_steps": total_steps,
                            "examples_in_epoch": example_count,
                            "next_sample": group_start + len(group),
                            "corruption_rng": rng.getstate(),
                            "mean_train_loss_to_step": epoch_loss / max(1, example_count),
                            "learning_rate": lr,
                            "corpus_fingerprint": corpus.fingerprint,
                            "checkpoint_every_steps": config.checkpoint_every_steps,
                        },
                    )
                    interval_checkpoints.append(interval_saved)
                    LOGGER.info(
                        "Raw pretrain interval checkpoint saved at optimizer step %d/%d: %s",
                        global_step,
                        total_steps,
                        interval_saved,
                    )
    
                if config.log_every > 0 and global_step % config.log_every == 0:
                    LOGGER.info(
                        "Raw pretrain epoch=%d step=%d/%d examples=%d mean_loss=%.6f lr=%.8f grad_norm=%.4f",
                        epoch,
                        global_step,
                        total_steps,
                        example_count,
                        epoch_loss / max(1, example_count),
                        lr,
                        grad_norm,
                    )
    
            validation_loss = evaluate_raw_pretraining(
                model,
                tokenizer,
                validation_segments,
                config,
                device,
            )
            record = {
                "epoch": epoch,
                "examples": example_count,
                "optimizer_steps": epoch_steps,
                "mean_train_loss": epoch_loss / max(1, example_count),
                "validation_loss": validation_loss,
                "global_optimizer_step": global_step,
            }
            history.append(record)
            metric = validation_loss if validation_loss is not None else record["mean_train_loss"]
            if metric < best_validation:
                best_validation = metric
                save_phase_checkpoint(
                    model,
                    optimizer,
                    best_path,
                    run_id=run_id,
                    phase="raw_text_denoising_pretraining_best",
                    metadata={"corpus": corpus.to_dict(), "record": record, "corruption_rng": rng.getstate()},
                )
            save_phase_checkpoint(
                model,
                optimizer,
                latest_path,
                run_id=run_id,
                phase="raw_text_denoising_pretraining_latest",
                metadata={"corpus": corpus.to_dict(), "record": record, "corruption_rng": rng.getstate()},
            )
            PRINTER.pretty("LANTRA RAW PRETRAIN", record, "success")
    
    except KeyboardInterrupt:
        LOGGER.warning(
            "Raw pretraining interrupted; saving recoverable checkpoint to %s",
            interrupted_path,
        )
        save_phase_checkpoint(
            model,
            optimizer,
            interrupted_path,
            run_id=run_id,
            phase="raw_text_denoising_pretraining_interrupted",
            metadata={
                "epoch": current_epoch,
                "global_optimizer_step": global_step,
                "total_optimizer_steps": total_steps,
                "corpus_fingerprint": corpus.fingerprint,
                "history": history,
            },
        )
        raise
    if best_path.is_file():
        model = LanguageTransformer.load_language_model(best_path, device=device, strict=True)
    test_loss = (
        evaluate_raw_pretraining(
            model,
            tokenizer,
            test_segments,
            config,
            device,
        )
        if evaluate_test_split
        else None
    )
    return model, {
        "status": "completed",
        "corpus": corpus.to_dict(),
        "train_segments": len(train_segments),
        "validation_segments": len(validation_segments),
        "test_segments": len(test_segments),
        "history": history,
        "interval_checkpoints": interval_checkpoints,
        "checkpoint_every_steps": config.checkpoint_every_steps,
        "segments_per_epoch_used": per_epoch_count,
        "full_train_split_covered_each_epoch": per_epoch_count >= len(train_segments),
        "best_objective": best_validation,
        "heldout_test_loss": test_loss,
        "test_evaluation_deferred": not evaluate_test_split,
        "checkpoint": str(best_path if best_path.is_file() else latest_path),
    }


def autocast_context(config: TrainerConfig, device: str) -> Any:
    """bf16 autocast on CUDA when the GPU supports it (``--amp auto|bf16``); otherwise a no-op."""
    if config.amp == "off" or not str(device).startswith("cuda"):
        return contextlib.nullcontext()
    runtime = torch_runtime()
    try:
        supported = bool(runtime.cuda.is_bf16_supported())
    except Exception:
        supported = False
    if not supported:
        return contextlib.nullcontext()
    return runtime.autocast(device_type="cuda", dtype=runtime.bfloat16)


def encode_ids(
    tokenizer: LanguageTokenizer,
    text: str,
    max_length: int,
    *,
    ensure_eos: bool = False,
    keep_tail: bool = False,
) -> List[int]:
    """Token ids including BOS/EOS.

    ``keep_tail`` truncates from the left, which is what a dialogue source needs: the latest user
    turn and the trailing ``assistant:`` cue matter most. ``ensure_eos`` guarantees that a
    truncated *target* still ends with EOS, otherwise the model never learns to stop on long replies.
    """
    ids = _encode_raw_ids(tokenizer, text, 1_000_000 if keep_tail else max_length)
    if keep_tail and len(ids) > max_length:
        ids = [ids[0]] + ids[-(max_length - 1):]
    if ensure_eos and ids and ids[-1] != int(tokenizer.eos_token_id):
        ids[-1] = int(tokenizer.eos_token_id)
    return ids


def _padded_tensors(sequences: Sequence[Sequence[int]], pad_id: int, device: str) -> Tuple[Any, Any]:
    runtime = torch_runtime()
    ids, valid = objectives.pad_sequences(sequences, pad_id)
    return (
        runtime.tensor(ids, dtype=runtime.long, device=device),
        runtime.tensor(valid, dtype=runtime.bool, device=device),
    )


def build_seq2seq_text(example: TrainingExample) -> Tuple[str, str]:
    assert example.task in SEQ2SEQ_TASKS
    assert example.source is not None and example.target is not None

    if example.task == "generation":
        source = f"task: generation\nprompt:\n{example.source}\nresponse:"
        target = example.target
    elif example.task == "classification":
        source = f"task: classification\ntext:\n{example.source}\nlabel:"
        target = example.target
    elif example.task == "translation":
        source_language = str(example.metadata.get("source_language", "unspecified"))
        target_language = str(example.metadata.get("target_language", "unspecified"))
        source = (
            "task: translation\n"
            f"source_language: {source_language}\n"
            f"target_language: {target_language}\n"
            f"source:\n{example.source}\ntranslation:"
        )
        target = example.target
    elif example.task == "summarization":
        source = f"task: summarization\ndocument:\n{example.source}\nsummary:"
        target = example.target
    elif example.task == "dialogue":
        source = f"task: dialogue\nconversation:\n{example.source}\nassistant:"
        target = example.target
    else:
        raise LantraTrainingError(f"Unsupported seq2seq task: {example.task}")
    return source, target


def seq2seq_id_pair(
    tokenizer: LanguageTokenizer,
    example: TrainingExample,
    config: TrainerConfig,
) -> Tuple[List[int], List[int]]:
    source_text, target_text = build_seq2seq_text(example)
    source = encode_ids(tokenizer, source_text, config.source_max_length, keep_tail=example.task == "dialogue")
    target = encode_ids(tokenizer, target_text, config.target_max_length, ensure_eos=True)
    return source, target


def seq2seq_batch_losses(
    model: LanguageTransformer,
    pad_id: int,
    pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    device: str,
    config: TrainerConfig,
) -> Any:
    """Per-example mean token cross-entropy, shape ``[n]``.

    Correct teacher forcing: the decoder consumes BOS..token[n-1] and predicts token[1]..EOS.
    Padding is masked in the encoder, in the decoder self-attention and in the loss, so a
    padded batch gives the same per-example loss as the example alone.
    """
    sources = [pair[0] for pair in pairs]
    decoder_inputs, labels = zip(*(objectives.teacher_forcing_split(pair[1]) for pair in pairs))
    src, src_valid = _padded_tensors(sources, pad_id, device)
    decoder_input, decoder_valid = _padded_tensors(decoder_inputs, pad_id, device)
    label_ids, label_valid = _padded_tensors(labels, pad_id, device)
    src_padding = ~src_valid
    with autocast_context(config, device):
        output = model.language_forward(
            src,
            decoder_input,
            src_key_padding_mask=src_padding,
            tgt_key_padding_mask=~decoder_valid,
            memory_key_padding_mask=src_padding,
            return_dict=True,
        )
        if isinstance(output, Mapping):
            logits = output.get("logits")
        elif isinstance(output, (tuple, list)):
            logits = output[0]
        else:
            logits = getattr(output, "logits", output)
        if logits is None:
            raise LantraTrainingError("Language model forward output did not contain logits.")
        per_token = model.compute_loss(logits.float(), label_ids, ignore_index=pad_id, reduction="none")
    per_token = per_token.reshape(label_ids.shape)
    mask = label_valid.to(per_token.dtype)
    return (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def pairwise_spec(task: str, config: TrainerConfig) -> Tuple[str, str, float]:
    if task == "embedding":
        prefix = "task: embedding\ntext:"
        return prefix, prefix, config.embedding_margin
    if task == "reranking":
        return "task: reranking\nquery:", "task: reranking\ndocument:", config.reranking_margin
    raise LantraTrainingError(f"Unsupported pairwise task: {task}")


def embed_id_batch(
    model: LanguageTransformer,
    id_lists: Sequence[Sequence[int]],
    pad_id: int,
    device: str,
    config: TrainerConfig,
) -> Any:
    """L2-normalised mean-pooled encoder embeddings (autograd retained), shape ``[n, d_model]``."""
    ids, valid = _padded_tensors(id_lists, pad_id, device)
    with autocast_context(config, device):
        memory = model.encode(ids, src_key_padding_mask=~valid)
    if memory.dim() != 3:
        raise LantraTrainingError(f"Encoder memory must be rank 3, got shape {list(memory.shape)}.")
    memory = memory.float()
    weight = valid.unsqueeze(-1).to(memory.dtype)
    pooled = (memory * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
    return pooled / pooled.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)


def pairwise_batch_losses(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    examples: Sequence[TrainingExample],
    config: TrainerConfig,
    device: str,
) -> Tuple[Any, List[Dict[str, Any]]]:
    runtime = torch_runtime()
    pad_id = int(tokenizer.pad_token_id)
    anchors: List[List[int]] = []
    positives: List[List[int]] = []
    negatives: List[List[int]] = []
    margins: List[float] = []
    for example in examples:
        assert example.anchor is not None and example.positive is not None and example.negative is not None
        query_prefix, document_prefix, margin = pairwise_spec(example.task, config)
        anchors.append(encode_ids(tokenizer, f"{query_prefix}\n{example.anchor}", config.embedding_max_length))
        positives.append(encode_ids(tokenizer, f"{document_prefix}\n{example.positive}", config.embedding_max_length))
        negatives.append(encode_ids(tokenizer, f"{document_prefix}\n{example.negative}", config.embedding_max_length))
        margins.append(float(margin))
    count = len(examples)
    embeddings = embed_id_batch(model, anchors + positives + negatives, pad_id, device, config)
    anchor, positive, negative = embeddings[:count], embeddings[count:2 * count], embeddings[2 * count:]
    positive_similarity = (anchor * positive).sum(dim=-1)
    negative_similarity = (anchor * negative).sum(dim=-1)
    margin_tensor = runtime.tensor(margins, dtype=positive_similarity.dtype, device=positive_similarity.device)
    losses = (margin_tensor - positive_similarity + negative_similarity).clamp_min(0.0)
    pos_values = positive_similarity.detach().cpu().tolist()
    neg_values = negative_similarity.detach().cpu().tolist()
    aux = [
        {"pairwise_correct": p > n, "positive_similarity": float(p), "negative_similarity": float(n)}
        for p, n in zip(pos_values, neg_values)
    ]
    return losses, aux


def example_batch_losses(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    examples: Sequence[TrainingExample],
    config: TrainerConfig,
    device: str,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Per-example losses ``[n]`` plus aux for examples of ONE kind (all seq2seq or all pairwise)."""
    kinds = {example.task in SEQ2SEQ_TASKS for example in examples}
    if len(kinds) != 1:
        raise LantraTrainingError("A micro-batch must contain either only seq2seq or only pairwise examples.")
    if kinds == {True}:
        pairs = [seq2seq_id_pair(tokenizer, example, config) for example in examples]
        losses = seq2seq_batch_losses(model, int(tokenizer.pad_token_id), pairs, device, config)
        return losses, [{} for _ in examples]
    return pairwise_batch_losses(model, tokenizer, examples, config, device)


def example_micro_batches(
    examples: Sequence[TrainingExample],
    config: TrainerConfig,
) -> List[List[TrainingExample]]:
    """Split into micro-batches of one kind each, length-sorted to minimise padding.

    Token counts are estimated from character counts (about 3.5 characters per BPE token), which is
    all that is needed to keep a micro-batch under ``max_batch_tokens`` padded tokens.
    """

    def approximate_tokens(example: TrainingExample) -> int:
        longest = max(len(value or "") for value in (example.source, example.target, example.anchor, example.positive, example.negative))
        return max(1, int(longest / 3.5) + 8) * (3 if example.task in PAIRWISE_TASKS else 1)  # triplets encode 3 texts

    batches: List[List[TrainingExample]] = []
    for kind in (SEQ2SEQ_TASKS, PAIRWISE_TASKS):
        group = sorted((e for e in examples if e.task in kind), key=approximate_tokens)
        batches.extend(
            objectives.micro_batches(
                group,
                max_items=config.batch_size,
                max_tokens=config.max_batch_tokens,
                length=approximate_tokens,
            )
        )
    return batches


def example_order(
    records: Sequence[TrainingExample],
    *,
    seed: int,
    epoch: int,
    balance_tasks: bool,
) -> List[TrainingExample]:
    """Return an epoch order without dropping or duplicating real examples.

    With task balancing enabled, task-specific queues are independently shuffled
    and consumed round-robin.  This improves local task mixture while preserving
    the empirical dataset exactly once per epoch.  It intentionally avoids both
    minority oversampling and majority undersampling; stronger balancing belongs
    in dataset design or an explicitly documented weighting policy.
    """
    rng = random.Random(seed + 104729 * epoch)
    if not balance_tasks:
        output = list(records)
        rng.shuffle(output)
        return output

    groups: Dict[str, List[TrainingExample]] = collections.defaultdict(list)
    for item in records:
        groups[item.task].append(item)
    for values in groups.values():
        rng.shuffle(values)

    active_tasks = [task for task in SUPPORTED_TASKS if groups.get(task)]
    if not active_tasks:
        return []
    rng.shuffle(active_tasks)
    positions = {task: 0 for task in active_tasks}
    output: List[TrainingExample] = []

    while len(output) < len(records):
        progressed = False
        for task in active_tasks:
            position = positions[task]
            values = groups[task]
            if position < len(values):
                output.append(values[position])
                positions[task] = position + 1
                progressed = True
        if not progressed:
            break

    if len(output) != len(records):
        raise LantraTrainingError(
            f"Internal epoch-order invariant failed: expected {len(records)} examples, got {len(output)}."
        )
    return output


def scheduled_learning_rate(
    step: int,
    total_steps: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if step <= 0:
        return 0.0 if warmup_steps > 0 else peak_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (step / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def set_optimizer_lr(optimizer: Any, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(value)


def finite_loss_value(loss: Any) -> float:
    value = float(loss.detach().cpu().item())
    if not math.isfinite(value):
        raise LantraTrainingError(f"Non-finite loss encountered: {value}.")
    return value


def task_weight(task: str) -> float:
    # Balanced sampling already equalizes task exposure.  Keep the objective
    # weights neutral so the report remains interpretable and users can assess
    # raw per-task losses instead of hiding arbitrary scaling constants.
    if task not in SUPPORTED_TASKS:
        raise LantraTrainingError(f"Unknown task weight requested: {task}")
    return 1.0


def train_epoch(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    optimizer: Any,
    records: Sequence[TrainingExample],
    config: TrainerConfig,
    device: str,
    *,
    epoch: int,
    total_optimizer_steps: int,
    effective_warmup_steps: int,
    global_optimizer_step: int,
    peak_lr: float,
    min_lr: float,
    checkpoint_callback: Optional[Callable[[int, int, EpochStats, float], None]] = None,
    start_sample: int = 0,
    max_difficulty: Optional[int] = None,
) -> Tuple[EpochStats, int]:
    """One epoch of micro-batched, gradient-accumulated training.

    ``gradient_accumulation`` is the number of *examples* per optimizer step; each group is split into
    padded micro-batches of at most ``batch_size`` examples. Every example's loss is divided by its
    group size, so the gradient is the same as accumulating the examples one by one.
    ``max_difficulty`` defers harder dialogue families to later epochs (see ``difficulty_for_epoch``).
    """
    runtime = torch_runtime()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    stats = EpochStats()
    eligible = [
        record for record in records
        if max_difficulty is None or int(record.metadata.get("difficulty", 1) or 1) <= max_difficulty
    ]
    ordered = example_order(
        eligible,
        seed=config.seed,
        epoch=epoch,
        balance_tasks=config.balance_tasks,
    )
    accumulation = config.gradient_accumulation
    if start_sample < 0 or start_sample > len(ordered) or (start_sample != len(ordered) and start_sample % accumulation):
        raise LantraTrainingError("Resume cursor must be a completed accumulation boundary.")

    for group_start in range(start_sample, len(ordered), accumulation):
        group = ordered[group_start:group_start + accumulation]
        group_size = len(group)
        for micro in example_micro_batches(group, config):
            losses, aux = example_batch_losses(model, tokenizer, micro, config, device)
            raw_values = [float(value) for value in losses.detach().float().cpu().tolist()]
            if not all(math.isfinite(value) for value in raw_values):
                raise LantraTrainingError(f"Non-finite loss encountered: {raw_values}.")
            weights = [task_weight(example.task) for example in micro]
            weight_tensor = runtime.tensor(weights, dtype=losses.dtype, device=losses.device)
            # Average each accumulation group by its actual size so the final partial group is not underweighted.
            ((losses * weight_tensor).sum() / float(group_size)).backward()
            for example, value, weight, extra in zip(micro, raw_values, weights, aux):
                stats.add_loss(example.task, value, value * weight)
                if "pairwise_correct" in extra:
                    stats.add_pairwise(example.task, bool(extra["pairwise_correct"]))

        global_optimizer_step += 1
        lr = scheduled_learning_rate(
            global_optimizer_step,
            total_optimizer_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
            warmup_steps=effective_warmup_steps,
        )
        set_optimizer_lr(optimizer, lr)
        grad_norm = float(model.clip_gradients(optimizer))
        if not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise LantraTrainingError(f"Non-finite gradient norm encountered: {grad_norm}.")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        stats.optimizer_steps += 1
        stats.grad_norm_sum += grad_norm

        if (
            checkpoint_callback is not None
            and config.checkpoint_every_steps > 0
            and global_optimizer_step % config.checkpoint_every_steps == 0
        ):
            checkpoint_callback(epoch, global_optimizer_step, stats, lr)

        processed = group_start + group_size
        if config.log_every > 0 and processed // config.log_every > group_start // config.log_every:
            LOGGER.info(
                "epoch=%d sample=%d/%d mean_loss=%.6f lr=%.2e grad_norm=%.3f optimizer_step=%d",
                epoch,
                processed,
                len(ordered),
                stats.raw_loss_sum / max(1, stats.examples),
                lr,
                grad_norm,
                global_optimizer_step,
            )

    return stats, global_optimizer_step


def difficulty_for_epoch(epoch: int, warmup_epochs: int, total_epochs: int) -> Optional[int]:
    """Difficulty ladder for dialogue families: epoch 1 -> level 1, epoch 2 -> level 2, then everything.

    Records without ``metadata.difficulty`` count as level 1, so other tasks are never deferred. The
    ladder is disabled (``None``) when ``warmup_epochs`` is 0 or when the stage is too short to
    reach the full set (a deferred family would otherwise never be trained).
    """
    if warmup_epochs <= 0 or total_epochs <= warmup_epochs or epoch > warmup_epochs:
        return None
    return max(1, epoch)


def normalize_eval_text(text: str) -> List[str]:
    return " ".join(text.lower().split()).split()


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    # O(min(n,m)) memory dynamic programming.
    if len(b) > len(a):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(current[-1], previous[j]))
        previous = current
    return previous[-1]


def token_f1(prediction: str, reference: str) -> float:
    pred = normalize_eval_text(prediction)
    ref = normalize_eval_text(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    pred_counts = collections.Counter(pred)
    ref_counts = collections.Counter(ref)
    overlap = sum((pred_counts & ref_counts).values())
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred = normalize_eval_text(prediction)
    ref = normalize_eval_text(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    lcs = lcs_length(pred, ref)
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def generate_predictions(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    sources: Sequence[str],
    tails: Sequence[bool],
    config: TrainerConfig,
    device: str,
    *,
    min_length: int = 2,
) -> List[str]:
    """Greedy-decode ``sources`` in padded batches with padding masks and anti-repetition constraints.

    Plain argmax decoding of an under-trained model loops (``meta meta meta``); the repetition penalty and
    no-repeat n-gram constraint make loops impossible, so what remains in the output is the model's real
    competence rather than a decoding artefact.
    """
    runtime = torch_runtime()
    pad_id = int(tokenizer.pad_token_id)
    encoded = [
        encode_ids(tokenizer, text, config.source_max_length, keep_tail=bool(tail))
        for text, tail in zip(sources, tails)
    ]
    max_len = min(config.target_max_length, int(model.config.max_position_embeddings) - 1)
    outputs: List[str] = [""] * len(encoded)
    order = sorted(range(len(encoded)), key=lambda index: len(encoded[index]))
    model.eval()
    for chunk in objectives.micro_batches(order, max_items=max(1, config.batch_size)):
        src, valid = _padded_tensors([encoded[index] for index in chunk], pad_id, device)
        with runtime.no_grad(), autocast_context(config, device):
            generated = model.generate_batch(
                src,
                src_key_padding_mask=~valid,
                max_len=max_len,
                min_length=min_length,
                repetition_penalty=config.generation_repetition_penalty,
                no_repeat_ngram_size=config.generation_no_repeat_ngram,
            )
        if generated.dim() != 2 or generated.size(0) != len(chunk):
            raise LantraTrainingError(f"Unexpected generated tensor shape: {list(generated.shape)}")
        for row, index in zip(generated, chunk):
            outputs[index] = tokenizer.decode(row, skip_special_tokens=True)
    return outputs


@dataclass(frozen=True)
class HealthContext:
    """Fixed prompts used to judge whether a checkpoint produces *usable* replies.

    Token-level validation loss cannot see a model that answers every prompt with the same canned
    sentence or loops forever; generation health can. ``templated`` carries the filler sentences the
    data audit found, so a model that re-learns them is penalised.
    """

    sources: Tuple[str, ...]
    prompts: Tuple[str, ...]
    labels: Tuple[str, ...]
    templated: Tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.sources)


def _last_user_text(conversation: str) -> str:
    for line in reversed(str(conversation).splitlines()):
        if line.lower().startswith("user:"):
            return line.split(":", 1)[1].strip()
    return str(conversation).strip()


def build_health_context(
    dataset: DatasetSplit,
    config: TrainerConfig,
    *,
    templated: Sequence[str] = (),
    taxonomy_path: str = "src/training/configs/lantra_dialogue_taxonomy.yaml",
) -> Optional[HealthContext]:
    """Monitor prompts = validation dialogues + the taxonomy's *monitor* probes (never used for tutoring)."""
    limit = config.health_probe_limit
    if limit <= 0:
        return None
    sources: List[str] = []
    prompts: List[str] = []
    labels: List[str] = []
    validation = [e for e in dataset.validation if e.task == "dialogue" and e.source]
    for example in validation[: max(0, limit // 2)]:
        sources.append(build_seq2seq_text(example)[0])
        prompts.append(_last_user_text(example.source or ""))
        labels.append(str(example.metadata.get("family", "validation")))
    try:
        from src.training.dialogue_teacher import load_taxonomy

        taxonomy = load_taxonomy(taxonomy_path)
        for family, prompt in taxonomy.probes("monitor"):
            if len(sources) >= limit:
                break
            example = TrainingExample(example_id="probe", task="dialogue", split=None, source=f"user: {prompt}", target="-")
            sources.append(build_seq2seq_text(example)[0])
            prompts.append(prompt)
            labels.append(family)
    except Exception as exc:  # taxonomy is optional; validation dialogues alone still give a signal
        LOGGER.warning("Dialogue taxonomy probes unavailable (%s: %s); using validation dialogues only.", type(exc).__name__, exc)
    if len(sources) < 4:
        return None
    return HealthContext(tuple(sources), tuple(prompts), tuple(labels), tuple(templated))


def probe_generation_health(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    context: HealthContext,
    config: TrainerConfig,
    device: str,
) -> Dict[str, Any]:
    outputs = generate_predictions(model, tokenizer, context.sources, [True] * len(context), config, device)
    report = generation_health(context.prompts, outputs, templated=context.templated)
    report["samples"] = [
        {"family": label, "prompt": prompt, "reply": output}
        for label, prompt, output in list(zip(context.labels, context.prompts, outputs))[:16]
    ]
    return report


def balanced_evaluation_subset(
    records: Sequence[TrainingExample],
    max_records: int,
) -> List[TrainingExample]:
    """Select evaluation records round-robin by task without changing their content.

    Early stopping is based on a macro task objective, so a capped validation
    sample must not accidentally omit a task simply because records are ordered
    by identifier or source file.  ``max_records == 0`` means evaluate all.
    """
    if max_records == 0 or max_records >= len(records):
        return list(records)
    buckets: Dict[str, List[TrainingExample]] = {task: [] for task in SUPPORTED_TASKS}
    for example in records:
        buckets[example.task].append(example)
    selected: List[TrainingExample] = []
    offsets = {task: 0 for task in SUPPORTED_TASKS}
    while len(selected) < max_records:
        progressed = False
        for task in SUPPORTED_TASKS:
            idx = offsets[task]
            bucket = buckets[task]
            if idx < len(bucket) and len(selected) < max_records:
                selected.append(bucket[idx])
                offsets[task] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected


def evaluate(
    model: LanguageTransformer,
    tokenizer: LanguageTokenizer,
    records: Sequence[TrainingExample],
    config: TrainerConfig,
    device: str,
    *,
    include_generation_metrics: bool,
) -> Dict[str, Any]:
    runtime = torch_runtime()
    model.eval()
    sampled = balanced_evaluation_subset(records, config.max_eval_records)
    if not sampled:
        raise LantraTrainingError("Evaluation split is empty.")

    loss_sum = 0.0
    task_loss_sum: Dict[str, float] = collections.defaultdict(float)
    task_count: Dict[str, int] = collections.defaultdict(int)
    pair_correct: Dict[str, int] = collections.defaultdict(int)
    pair_total: Dict[str, int] = collections.defaultdict(int)

    with runtime.no_grad():
        for micro in example_micro_batches(sampled, config):
            losses, aux_items = example_batch_losses(model, tokenizer, micro, config, device)
            values = [float(v) for v in losses.detach().float().cpu().tolist()]
            if not all(math.isfinite(v) for v in values):
                raise LantraTrainingError(f"Non-finite validation loss encountered: {values}.")
            for example, value, aux in zip(micro, values, aux_items):
                loss_sum += value
                task_loss_sum[example.task] += value
                task_count[example.task] += 1
                if "pairwise_correct" in aux:
                    pair_total[example.task] += 1
                    if aux["pairwise_correct"]:
                        pair_correct[example.task] += 1

    vocab_baseline = max(1.0, math.log(max(2, len(tokenizer.vocab))))
    task_metrics: Dict[str, Any] = {}
    normalized_task_losses: List[float] = []
    for task in SUPPORTED_TASKS:
        count = task_count.get(task, 0)
        mean_task_loss = task_loss_sum.get(task, 0.0) / count if count else None
        pair_accuracy = (
            pair_correct.get(task, 0) / pair_total.get(task, 1)
            if pair_total.get(task, 0)
            else None
        )
        normalized_loss = None
        if mean_task_loss is not None:
            if task in SEQ2SEQ_TASKS:
                normalized_loss = mean_task_loss / vocab_baseline
            elif task == "embedding":
                normalized_loss = mean_task_loss / max(config.embedding_margin, 1e-6)
            elif task == "reranking":
                normalized_loss = mean_task_loss / max(config.reranking_margin, 1e-6)
            if normalized_loss is not None:
                normalized_task_losses.append(float(normalized_loss))
        task_metrics[task] = {
            "examples": count,
            "mean_loss": mean_task_loss,
            "normalized_loss": normalized_loss,
            "pairwise_accuracy": pair_accuracy,
        }

    metrics: Dict[str, Any] = {
        "examples": len(sampled),
        "mean_loss": loss_sum / len(sampled),
        "macro_normalized_task_loss": (
            sum(normalized_task_losses) / len(normalized_task_losses)
            if normalized_task_losses else None
        ),
        "tasks": task_metrics,
    }
    seq_losses = [
        task_loss_sum[task] / task_count[task]
        for task in SEQ2SEQ_TASKS
        if task_count.get(task, 0)
    ]
    if seq_losses:
        seq_mean = sum(seq_losses) / len(seq_losses)
        metrics["seq2seq_mean_task_loss"] = seq_mean
        metrics["seq2seq_task_perplexity"] = math.exp(min(50.0, seq_mean))

    if include_generation_metrics and config.generation_eval_records > 0:
        generative: Dict[str, Any] = {}
        for task in SEQ2SEQ_TASKS:
            candidates = [item for item in sampled if item.task == task][: config.generation_eval_records]
            if not candidates:
                continue
            sources = [build_seq2seq_text(example)[0] for example in candidates]
            predictions = generate_predictions(
                model, tokenizer, sources, [example.task == "dialogue" for example in candidates], config, device,
            )
            exact = 0
            f1_values: List[float] = []
            rouge_values: List[float] = []
            examples_payload: List[Dict[str, str]] = []
            for example, prediction in zip(candidates, predictions):
                assert example.target is not None
                reference = example.target
                pred_normalized = " ".join(normalize_eval_text(prediction))
                ref_normalized = " ".join(normalize_eval_text(reference))
                exact += int(pred_normalized == ref_normalized)
                f1_values.append(token_f1(prediction, reference))
                rouge_values.append(rouge_l_f1(prediction, reference))
                examples_payload.append({
                    "id": example.example_id,
                    "prediction": prediction[:1000],
                    "reference": reference[:1000],
                })
            generative[task] = {
                "examples": len(candidates),
                "exact_match": exact / len(candidates),
                "token_f1": sum(f1_values) / len(f1_values),
                "rouge_l_f1": sum(rouge_values) / len(rouge_values),
                "samples": examples_payload,
            }
            if task == "dialogue":
                generative[task]["health"] = generation_health(
                    [_last_user_text(example.source or "") for example in candidates], predictions,
                )
        metrics["generation_quality"] = generative

    return metrics


def validation_objective(metrics: Mapping[str, Any]) -> float:
    value = metrics.get("macro_normalized_task_loss")
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise LantraTrainingError(f"Invalid validation macro normalized task loss: {value!r}")
    return float(value)


def count_optimizer_steps(train_size: int, epochs: int, accumulation: int) -> int:
    per_epoch = int(math.ceil(train_size / accumulation))
    return max(1, per_epoch * epochs)


def save_checkpoint(
    model: LanguageTransformer,
    optimizer: Optional[Any],
    path: Path,
    *,
    run_id: str,
    dataset: DatasetSplit,
    config: TrainerConfig,
    epoch: int,
    global_optimizer_step: int,
    validation_metrics: Optional[Mapping[str, Any]] = None,
    status: str,
    stage_name: str = "supervised",
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    metadata = {
        "trainer": "train_lantra",
        "run_id": run_id,
        "stage": stage_name,
        "status": status,
        "epoch": epoch,
        "global_optimizer_step": global_optimizer_step,
        "dataset_fingerprint": dataset.fingerprint,
        "dataset_counts": dataset.counts(),
        "trainer_config": config.to_dict(),
        "rng_state": capture_training_rng(),
        "objective_contract": OBJECTIVE_CONTRACT,
        "validation_metrics": dict(validation_metrics or {}),
        "saved_at": utc_now(),
    }
    if extra_metadata:
        metadata["training_progress"] = dict(extra_metadata)
    return model.save_language_model(
        path,
        lang_metadata=metadata,
        optimizer=optimizer,
    )


def stage_learning_rates(config: TrainerConfig, stage_name: str) -> Tuple[float, float]:
    """``(peak, minimum)`` learning rate for a stage.

    Supervised specialisation uses its own, lower rate; the earlier curriculum stages use a scaled-down
    pretraining rate so a short retrieval or reasoning stage cannot overwrite what raw pretraining built.
    """
    if stage_name == "supervised":
        return config.supervised_learning_rate, config.supervised_min_learning_rate
    scale = config.pretrain_stage_lr_scale
    return config.learning_rate * scale, config.min_learning_rate * scale


def make_rehearsal_examples(
    segments: Sequence[str],
    count: int,
    *,
    seed: int,
    min_words: int = 24,
    prefix_words: int = 24,
    continuation_words: int = 40,
) -> List[TrainingExample]:
    """Continuation examples drawn from the raw train split, mixed into the encoder-only retrieval stage.

    Stage 2B trains the encoder through the tied embeddings; without generation examples in the mix it
    shifts shared weights the decoder depends on and the decoder is damaged. A few thousand continuation
    examples keep it anchored. Uses the ``generation`` task, so they flow through the normal seq2seq path.
    """
    if count <= 0 or not segments:
        return []
    rng = random.Random(seed + 7919)
    indexes = list(range(len(segments)))
    rng.shuffle(indexes)
    examples: List[TrainingExample] = []
    for index in indexes:
        tokens = str(segments[index]).split()
        if len(tokens) < min_words + 8:
            continue
        start = rng.randrange(0, max(1, len(tokens) - (min_words + 8)))
        window = tokens[start:start + prefix_words + continuation_words]
        cut = max(8, min(prefix_words, len(window) - 8))
        digest = hashlib.sha256(" ".join(window).encode("utf-8")).hexdigest()[:16]
        examples.append(TrainingExample(
            example_id=f"rehearsal-{digest}",
            task="generation",
            split="train",
            source=" ".join(window[:cut]),
            target=" ".join(window[cut:]),
            metadata={"rehearsal": True, "origin": "raw_continuation"},
            provenance="rehearsal:raw_continuation",
        ))
        if len(examples) >= count:
            break
    return examples


def train(
    config: TrainerConfig,
    dataset: DatasetSplit,
    tokenizer: LanguageTokenizer,
    model: LanguageTransformer,
    device: str,
    run_id: str,
    *,
    stage_name: str = "supervised",
    epochs: Optional[int] = None,
    evaluate_test_split: bool = True,
    resume_checkpoint: Optional[Path] = None,
    health: Optional[HealthContext] = None,
) -> Dict[str, Any]:
    """Train one explicit LANTRA objective stage.

    Each stage gets a fresh optimizer/schedule but starts from the selected best
    model of the preceding stage. Checkpoint selection combines validation loss with a generation-health
    penalty when a ``health`` context is supplied, so a collapsed model never wins on loss alone.
    Intermediate curriculum stages deliberately do not inspect their test split;
    their test metrics are deferred until the entire training sequence finishes.
    """
    stage_epochs = config.epochs if epochs is None else int(epochs)
    if stage_epochs <= 0:
        raise LantraTrainingError(f"Stage {stage_name!r} epochs must be > 0.")
    if not dataset.train or not dataset.validation:
        raise LantraTrainingError(
            f"Stage {stage_name!r} requires non-empty train and validation splits."
        )
    if evaluate_test_split and not dataset.test:
        raise LantraTrainingError(f"Stage {stage_name!r} requested test evaluation with an empty test split.")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_slug = re.sub(r"[^a-z0-9]+", "_", str(stage_name).strip().lower()).strip("_") or "stage"
    checkpoint_prefix = "lantra" if stage_slug == "supervised" else f"lantra_{stage_slug}"
    best_path = output_dir / f"{checkpoint_prefix}_best.pt"
    latest_path = output_dir / f"{checkpoint_prefix}_latest.pt"
    final_path = (
        output_dir / f"lantra_{run_id}.pt"
        if stage_slug == "supervised"
        else output_dir / f"{checkpoint_prefix}_{run_id}.pt"
    )

    optimizer = model.configure_optimizer()
    stage_peak_lr, stage_min_lr = stage_learning_rates(config, stage_name)
    best_health: Optional[Dict[str, Any]] = None
    healthy_epochs = 0
    total_optimizer_steps = count_optimizer_steps(
        len(dataset.train), stage_epochs, config.gradient_accumulation
    )
    effective_warmup_steps = min(
        config.warmup_steps,
        max(1, total_optimizer_steps // 10) if config.warmup_steps > 0 else 0,
    )
    global_optimizer_step = 0
    best_validation_objective = float("inf")
    best_epoch = 0
    best_global_optimizer_step = 0
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []
    interval_checkpoints: List[str] = []
    start_epoch = 1
    resume_state = _restore_stage_optimizer(
        resume_checkpoint,
        optimizer,
        expected_stage=stage_name,
        dataset_fingerprint=dataset.fingerprint,
    )
    resume_sample = 0
    if resume_state is not None:
        resumed_epoch = int(resume_state.get("epoch", 0))
        global_optimizer_step = int(resume_state.get("global_optimizer_step", 0))
        status = str(resume_state.get("status", "")).casefold()
        start_epoch = max(1, resumed_epoch if status == "interval" else resumed_epoch + 1)
        metadata = resume_state.get("metadata", {})
        if status == "interrupted":
            raise LantraTrainingError("Interrupted legacy snapshots may contain a partial optimizer update; resume a completed interval/latest checkpoint explicitly.")
        if status == "interval":
            progress = metadata.get("training_progress", {})
            if "next_sample" not in progress or "rng_state" not in metadata:
                raise LantraTrainingError("Legacy interval checkpoint lacks an exact cursor/RNG state. Use --init-from with --weights-only for intentional continuation.")
            resume_sample = int(progress["next_sample"])
        restore_training_rng(metadata.get("rng_state", {}))
        validation = metadata.get("validation_metrics", {}) if isinstance(metadata, Mapping) else {}
        if isinstance(validation, Mapping):
            value = validation.get("selection_objective")
            if value is None:
                value = validation.get("macro_normalized_task_loss")
            if value is None:
                value = validation.get("best_validation_objective")
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                best_validation_objective = float(value)
                best_epoch = resumed_epoch
                best_global_optimizer_step = global_optimizer_step
        LOGGER.info(
            "Resuming LANTRA stage=%s at epoch=%d global_step=%d dataset=%s",
            stage_name, start_epoch, global_optimizer_step, dataset.fingerprint[:16],
        )

    def save_interval_checkpoint(
        epoch: int,
        optimizer_step: int,
        stats: EpochStats,
        learning_rate: float,
    ) -> None:
        interval_path = output_dir / (
            f"{checkpoint_prefix}_{run_id}_step_{optimizer_step:08d}.pt"
        )
        saved = save_checkpoint(
            model,
            optimizer,
            interval_path,
            run_id=run_id,
            dataset=dataset,
            config=config,
            epoch=epoch,
            global_optimizer_step=optimizer_step,
            validation_metrics=None,
            status="interval",
            stage_name=stage_name,
            extra_metadata={
                "checkpoint_kind": "optimizer_step_interval",
                "checkpoint_every_steps": config.checkpoint_every_steps,
                "learning_rate": learning_rate,
                "epoch_progress": stats.to_dict(),
                "next_sample": (resume_sample if epoch == start_epoch else 0) + stats.examples,
            },
        )
        interval_checkpoints.append(saved)
        LOGGER.info(
            "LANTRA stage=%s interval checkpoint optimizer_step=%d/%d: %s",
            stage_name,
            optimizer_step,
            total_optimizer_steps,
            saved,
        )

    LOGGER.info(
        "Training LANTRA stage=%s train=%d validation=%d test=%d epochs=%d device=%s "
        "total_optimizer_steps=%d warmup_steps=%d lr=%.2e->%.2e batch=%d accumulation=%d health_probes=%d",
        stage_name,
        len(dataset.train),
        len(dataset.validation),
        len(dataset.test),
        stage_epochs,
        device,
        total_optimizer_steps,
        effective_warmup_steps,
        stage_peak_lr,
        stage_min_lr,
        config.batch_size,
        config.gradient_accumulation,
        len(health) if health is not None else 0,
    )

    try:
        for epoch in range(start_epoch, stage_epochs + 1):
            epoch_started = time.perf_counter()
            train_stats, global_optimizer_step = train_epoch(
                model,
                tokenizer,
                optimizer,
                dataset.train,
                config,
                device,
                epoch=epoch,
                total_optimizer_steps=total_optimizer_steps,
                effective_warmup_steps=effective_warmup_steps,
                global_optimizer_step=global_optimizer_step,
                peak_lr=stage_peak_lr,
                min_lr=stage_min_lr,
                checkpoint_callback=save_interval_checkpoint,
                start_sample=resume_sample if epoch == start_epoch else 0,
                max_difficulty=difficulty_for_epoch(epoch, config.difficulty_warmup_epochs, stage_epochs),
            )
            validation_metrics = evaluate(
                model,
                tokenizer,
                dataset.validation,
                config,
                device,
                include_generation_metrics=False,
            )
            val_loss = validation_objective(validation_metrics)
            health_report: Optional[Dict[str, Any]] = None
            if health is not None:
                health_report = probe_generation_health(model, tokenizer, health, config, device)
                validation_metrics["generation_health"] = health_report
                if objectives.is_healthy(health_report, max_penalty=config.health_max_penalty):
                    healthy_epochs += 1
            selection = objectives.selection_objective(
                val_loss,
                float(health_report["penalty"]) if health_report is not None else None,
                weight=config.health_weight,
            )
            validation_metrics["selection_objective"] = selection
            elapsed = time.perf_counter() - epoch_started
            record = {
                "stage": stage_name,
                "epoch": epoch,
                "seconds": elapsed,
                "global_optimizer_step": global_optimizer_step,
                "learning_rate": float(optimizer.param_groups[0].get("lr", 0.0)),
                "train": train_stats.to_dict(),
                "validation": validation_metrics,
            }
            history.append(record)

            improved = selection < best_validation_objective - config.min_delta
            if improved:
                best_validation_objective = selection
                best_health = health_report
                best_epoch = epoch
                best_global_optimizer_step = global_optimizer_step
                epochs_without_improvement = 0
                save_checkpoint(
                    model,
                    optimizer,
                    best_path,
                    run_id=run_id,
                    dataset=dataset,
                    config=config,
                    epoch=epoch,
                    global_optimizer_step=global_optimizer_step,
                    validation_metrics=validation_metrics,
                    status="best",
                    stage_name=stage_name,
                )
            else:
                epochs_without_improvement += 1

            save_checkpoint(
                model,
                optimizer,
                latest_path,
                run_id=run_id,
                dataset=dataset,
                config=config,
                epoch=epoch,
                global_optimizer_step=global_optimizer_step,
                validation_metrics=validation_metrics,
                status="latest",
                stage_name=stage_name,
            )

            PRINTER.pretty(
                "LANTRA STAGE EPOCH",
                {
                    "stage": stage_name,
                    "epoch": epoch,
                    "seconds": round(elapsed, 3),
                    "train_loss": train_stats.raw_loss_sum / max(1, train_stats.examples),
                    "validation_objective": val_loss,
                    "generation_health_penalty": health_report.get("penalty") if health_report else None,
                    "selection_objective": selection,
                    "best_validation_objective": best_validation_objective,
                    "best_epoch": best_epoch,
                    "optimizer_step": global_optimizer_step,
                    "learning_rate": optimizer.param_groups[0].get("lr"),
                    "early_stop_counter": f"{epochs_without_improvement}/{config.patience}",
                },
                "success" if improved else "info",
            )

            if epochs_without_improvement >= config.patience:
                LOGGER.info(
                    "Early stopping stage=%s after epoch %d; best epoch=%d validation_objective=%.6f",
                    stage_name,
                    epoch,
                    best_epoch,
                    best_validation_objective,
                )
                break

    except KeyboardInterrupt:
        interrupted_path = output_dir / f"{checkpoint_prefix}_interrupted.pt"
        LOGGER.warning(
            "Training stage=%s interrupted; saving recoverable checkpoint to %s",
            stage_name,
            interrupted_path,
        )
        save_checkpoint(
            model,
            optimizer,
            interrupted_path,
            run_id=run_id,
            dataset=dataset,
            config=config,
            epoch=history[-1]["epoch"] if history else 0,
            global_optimizer_step=global_optimizer_step,
            validation_metrics=history[-1]["validation"] if history else None,
            status="interrupted",
            stage_name=stage_name,
        )
        raise

    if not best_path.is_file():
        raise LantraTrainingError(f"Stage {stage_name!r} completed without producing a best checkpoint.")
    if health is not None and healthy_epochs == 0:
        LOGGER.warning(
            "Stage %s: no epoch produced healthy replies (penalty <= %.2f). The selected checkpoint is the least "
            "degenerate one, but it should not be deployed; inspect generation_health.samples in the report.",
            stage_name, config.health_max_penalty,
        )

    LOGGER.info("Reloading best LANTRA checkpoint for stage=%s: %s", stage_name, best_path)
    best_model = LanguageTransformer.load_language_model(best_path, device=device, strict=True)
    test_metrics = None
    if evaluate_test_split:
        test_metrics = evaluate(
            best_model,
            tokenizer,
            dataset.test,
            config,
            device,
            include_generation_metrics=True,
        )

    final_saved = save_checkpoint(
        best_model,
        None,
        final_path,
        run_id=run_id,
        dataset=dataset,
        config=config,
        epoch=best_epoch,
        global_optimizer_step=best_global_optimizer_step,
        validation_metrics={
            "selection_metric": "selection_objective" if health is not None else "macro_normalized_task_loss",
            "best_validation_objective": best_validation_objective,
            "generation_health": best_health,
        },
        status="final_best",
        stage_name=stage_name,
        extra_metadata={
            "test_evaluation_deferred": not evaluate_test_split,
        },
    )

    return {
        "status": "completed",
        "stage": stage_name,
        "best_epoch": best_epoch,
        "selection_metric": "selection_objective" if health is not None else "macro_normalized_task_loss",
        "best_validation_objective": best_validation_objective,
        "best_generation_health": best_health,
        "healthy_epochs": healthy_epochs,
        "best_global_optimizer_step": best_global_optimizer_step,
        "epochs_requested": stage_epochs,
        "epochs_completed": len(history),
        "global_optimizer_steps": global_optimizer_step,
        "history": history,
        "test": test_metrics,
        "test_evaluation_deferred": not evaluate_test_split,
        "checkpoint_every_steps": config.checkpoint_every_steps,
        "interval_checkpoints": interval_checkpoints,
        "checkpoints": {
            "best": str(best_path),
            "latest": str(latest_path),
            "final": final_saved,
        },
        "model_stats": best_model.stats().to_dict(),
    }


def dataset_from_phase_partition(
    partition: PhasePartition,
    parent: DatasetSplit,
) -> Optional[DatasetSplit]:
    if partition.empty:
        return None
    return DatasetSplit(
        train=tuple(partition.train),
        validation=tuple(partition.validation),
        test=tuple(partition.test),
        files=parent.files,
        fingerprint=partition.fingerprint,
        duplicate_count=0,
    )


def train_explicit_stage(
    config: TrainerConfig,
    dataset: Optional[DatasetSplit],
    tokenizer: LanguageTokenizer,
    model: LanguageTransformer,
    device: str,
    run_id: str,
    *,
    stage_name: str,
    epochs: int,
    evaluate_test_split: bool,
    resume_checkpoint: Optional[Path] = None,
    health: Optional[HealthContext] = None,
) -> Tuple[LanguageTransformer, Dict[str, Any]]:
    if dataset is None:
        return model, {"status": "skipped", "reason": "no records for stage", "stage": stage_name}
    if epochs <= 0:
        return model, {"status": "skipped", "reason": "configured epochs=0", "stage": stage_name}
    result = train(
        config,
        dataset,
        tokenizer,
        model,
        device,
        run_id,
        stage_name=stage_name,
        epochs=epochs,
        evaluate_test_split=evaluate_test_split,
        resume_checkpoint=resume_checkpoint,
        health=health,
    )
    selected = Path(result["checkpoints"]["final"])
    model = LanguageTransformer.load_language_model(selected, device=device, strict=True)
    return model, result

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train_lantra",
        description=(
            "Stage-train SLAI's native LanguageTransformer: BPE/GloVe bootstrap, "
            "raw-text self-supervision, then optional seven-task specialization."
        ),
    )
    parser.add_argument(
        "--data",
        action="append",
        default=[],
        help="Optional supervised JSON/JSONL file or directory. Repeatable.",
    )
    parser.add_argument(
        "--raw-text",
        action="append",
        default=[],
        help="Additional raw/document corpus file or directory. Supports TXT/MD/HTML/DOCX/EPUB/PDF/JSON/JSONL; data/library is always included automatically.",
    )
    parser.add_argument(
        "--glove",
        default=None,
        help="Optional GloVe JSON path. Default: auto-select highest compatible file from data/embeddings/.",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)

    # Supervised specialization.
    parser.add_argument("--epochs", type=int, default=int(os.getenv("SLAI_LANTRA_EPOCHS", "12")))
    parser.add_argument(
        "--gradient-accumulation", type=int, default=32,
        help="Examples per optimizer step (split into padded micro-batches of --batch-size).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size (examples) for training and evaluation.")
    parser.add_argument("--max-batch-tokens", type=int, default=6144, help="Padded-token budget per micro-batch; lower it if you run out of memory.")
    parser.add_argument("--amp", choices=("auto", "bf16", "off"), default="auto", help="bf16 autocast on CUDA GPUs that support it; no effect on CPU.")
    parser.add_argument("--supervised-learning-rate", type=float, default=2e-4, help="Peak LR of the final supervised stage.")
    parser.add_argument("--supervised-min-learning-rate", type=float, default=2e-6)
    parser.add_argument("--pretrain-stage-lr-scale", type=float, default=0.5, help="LR multiplier for curriculum stages 2A-agent/2B/2C.")
    parser.add_argument("--raw-objective-mix", default=objectives.DEFAULT_OBJECTIVE_MIX, help="Raw pretraining objectives, e.g. continuation=0.45,span_infill=0.40,denoise=0.15.")
    parser.add_argument("--health-weight", type=float, default=0.5, help="Weight of the generation-health penalty in checkpoint selection.")
    parser.add_argument("--health-max-penalty", type=float, default=0.25, help="Penalty above which an epoch counts as unhealthy.")
    parser.add_argument("--health-probe-limit", type=int, default=64, help="Prompts generated each epoch to judge reply health (0 disables).")
    parser.add_argument("--rehearsal-examples", type=int, default=2000, help="Raw-text continuation examples mixed into phase 2B (0 disables).")
    parser.add_argument("--dialogue-duplicate-cap", type=int, default=12, help="Maximum identical dialogue replies kept (0 disables).")
    parser.add_argument("--difficulty-warmup-epochs", type=int, default=2, help="Epochs of the dialogue difficulty ladder (0 disables).")
    parser.add_argument("--generation-repetition-penalty", type=float, default=1.15)
    parser.add_argument("--generation-no-repeat-ngram", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-6)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--source-max-length", type=int, default=384)
    parser.add_argument("--target-max-length", type=int, default=160)
    parser.add_argument("--embedding-max-length", type=int, default=192)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=os.getenv("SLAI_LANTRA_DEVICE", "auto"))
    parser.add_argument("--embedding-margin", type=float, default=0.20)
    parser.add_argument("--reranking-margin", type=float, default=0.15)
    parser.add_argument("--max-eval-records", type=int, default=2000)
    parser.add_argument("--generation-eval-records", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=int(os.getenv("SLAI_LANTRA_CHECKPOINT_EVERY_STEPS", "1000")),
        help=(
            "Save a recoverable checkpoint every N optimizer steps in raw and supervised training. "
            "Default: 1000. Use 0 to disable interval checkpoints. Best/latest epoch checkpoints remain enabled."
        ),
    )
    parser.add_argument("--min-task-samples", type=int, default=8)
    parser.add_argument("--no-balance-tasks", action="store_true")
    parser.add_argument(
        "--require-all-supervised-tasks",
        action="store_true",
        help="Fail unless all seven task types are present in real Phase 3 train/validation/test.",
    )

    # Agent-enriched curriculum scheduling.
    parser.add_argument(
        "--no-agent-curriculum",
        action="store_true",
        help="Ignore agent-enriched 2A/2B/2C records while still allowing real Phase 3 supervision.",
    )
    parser.add_argument(
        "--curriculum-2a-epochs",
        type=int,
        default=int(os.getenv("SLAI_LANTRA_2A_EPOCHS", "1")),
    )
    parser.add_argument(
        "--curriculum-2b-epochs",
        type=int,
        default=int(os.getenv("SLAI_LANTRA_2B_EPOCHS", "1")),
    )
    parser.add_argument(
        "--curriculum-2c-epochs",
        type=int,
        default=int(os.getenv("SLAI_LANTRA_2C_EPOCHS", "1")),
    )
    parser.add_argument(
        "--curriculum-min-task-samples",
        type=int,
        default=2,
        help="Minimum training examples per active task within each curriculum phase.",
    )

    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate local checkpoint on explicit held-out data without optimization or teacher APIs.")
    parser.add_argument("--weights-only", action="store_true", help="Load checkpoint parameters but intentionally reset optimizer, RNG and stage progression.")

    # Tokenizer.
    parser.add_argument("--retrain-tokenizer", action="store_true")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=50_000)
    parser.add_argument(
        "--tokenizer-vocab",
        default=None,
        help="BPE vocab JSON to use instead of language_config.yaml's bpe_vocab_path (e.g. an extended-alphabet copy); "
             "the configured merges are kept. Requires a --library-analysis profile whose vocab size matches it.",
    )
    parser.add_argument("--tokenizer-min-frequency", type=int, default=2)

    # GloVe semantic bootstrap.
    parser.add_argument("--no-glove-bootstrap", action="store_true")
    parser.add_argument("--glove-epochs", type=int, default=1)
    parser.add_argument("--glove-batch-size", type=int, default=128)
    parser.add_argument("--glove-max-tokens", type=int, default=0, help="0 means all vocabulary matches.")
    parser.add_argument("--glove-learning-rate", type=float, default=1e-4)

    # Raw-text self-supervised denoising.
    parser.add_argument("--raw-pretrain-epochs", type=int, default=2)
    parser.add_argument("--raw-segments-per-epoch", type=int, default=-1, help="-1 = auto (20,000 on CPU, all on GPU); 0 = all loaded segments.")
    parser.add_argument("--raw-max-segments", type=int, default=100_000, help="0 means no corpus loading cap.")
    parser.add_argument("--raw-validation-fraction", type=float, default=0.02)
    parser.add_argument("--raw-test-fraction", type=float, default=0.02)
    parser.add_argument("--raw-corruption-probability", type=float, default=0.15)
    parser.add_argument("--raw-min-chars", type=int, default=40)
    parser.add_argument("--raw-chunk-chars", type=int, default=2000)
    parser.add_argument("--raw-max-length", type=int, default=256)

    parser.add_argument(
        "--library-analysis",
        default=None,
        help=(
            "Path to analyze_lantra_library.py JSON analysis or generated YAML recommendation. By default the trainer "
            "auto-discovers the freshest analyzer output and uses language_transformer.base_overrides."
        ),
    )
    parser.add_argument(
        "--continual-state",
        default=DEFAULT_CONTINUAL_STATE,
        help="Persistent state file used to resume the last checkpoint and skip already-consumed library files.",
    )
    parser.add_argument(
        "--no-auto-resume",
        action="store_true",
        help="Do not automatically resume from the last LANTRA checkpoint recorded/discovered by continual training.",
    )
    parser.add_argument(
        "--no-incremental-library",
        action="store_true",
        help="Re-read all data/library documents instead of training only files not yet recorded in continual state.",
    )

    parser.add_argument(
        "--init-from",
        default=None,
        help=(
            "Warm-start from an existing SLAI LanguageTransformer checkpoint. "
            "Automatic GloVe reinitialization is skipped for warm starts unless --glove is explicitly provided."
        ),
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainerConfig:
    analysis_path, recommended_overrides, recommended_profile = load_recommended_model_config(
        str(args.library_analysis) if args.library_analysis else None
    )
    config = TrainerConfig(
        data_paths=tuple(args.data),
        raw_text_paths=tuple(args.raw_text),
        glove_path=str(args.glove) if args.glove else None,
        output_dir=str(args.output_dir),
        report_dir=str(args.report_dir),
        epochs=int(args.epochs),
        gradient_accumulation=int(args.gradient_accumulation),
        learning_rate=float(args.learning_rate),
        min_learning_rate=float(args.min_learning_rate),
        warmup_steps=int(args.warmup_steps),
        weight_decay=float(args.weight_decay),
        clip_grad=float(args.clip_grad),
        label_smoothing=float(args.label_smoothing),
        source_max_length=int(args.source_max_length),
        target_max_length=int(args.target_max_length),
        embedding_max_length=int(args.embedding_max_length),
        raw_max_length=int(args.raw_max_length),
        validation_fraction=float(args.validation_fraction),
        test_fraction=float(args.test_fraction),
        patience=int(args.patience),
        min_delta=float(args.min_delta),
        seed=int(args.seed),
        device=str(args.device),
        embedding_margin=float(args.embedding_margin),
        reranking_margin=float(args.reranking_margin),
        max_eval_records=int(args.max_eval_records),
        generation_eval_records=int(args.generation_eval_records),
        log_every=int(args.log_every),
        checkpoint_every_steps=int(args.checkpoint_every_steps),
        min_task_samples=int(args.min_task_samples),
        balance_tasks=not bool(args.no_balance_tasks),
        retrain_tokenizer=bool(args.retrain_tokenizer),
        tokenizer_vocab_path=str(args.tokenizer_vocab) if args.tokenizer_vocab else None,
        tokenizer_vocab_size=int(args.tokenizer_vocab_size),
        tokenizer_min_frequency=int(args.tokenizer_min_frequency),
        init_from=str(args.init_from) if args.init_from else None,
        require_all_supervised_tasks=bool(args.require_all_supervised_tasks),
        curriculum_enabled=not bool(args.no_agent_curriculum),
        curriculum_2a_epochs=int(args.curriculum_2a_epochs),
        curriculum_2b_epochs=int(args.curriculum_2b_epochs),
        curriculum_2c_epochs=int(args.curriculum_2c_epochs),
        curriculum_min_task_samples=int(args.curriculum_min_task_samples),
        glove_bootstrap=not bool(args.no_glove_bootstrap),
        glove_epochs=int(args.glove_epochs),
        glove_batch_size=int(args.glove_batch_size),
        glove_max_tokens=int(args.glove_max_tokens),
        glove_learning_rate=float(args.glove_learning_rate),
        raw_pretrain_epochs=int(args.raw_pretrain_epochs),
        raw_segments_per_epoch=int(args.raw_segments_per_epoch),
        raw_max_segments=int(args.raw_max_segments),
        raw_validation_fraction=float(args.raw_validation_fraction),
        raw_test_fraction=float(args.raw_test_fraction),
        raw_corruption_probability=float(args.raw_corruption_probability),
        raw_min_chars=int(args.raw_min_chars),
        raw_chunk_chars=int(args.raw_chunk_chars),
        library_analysis_path=analysis_path,
        recommended_model_overrides=recommended_overrides,
        recommended_profile=recommended_profile,
        continual_state_path=str(args.continual_state),
        auto_resume=not bool(args.no_auto_resume),
        incremental_library=not bool(args.no_incremental_library),
        batch_size=int(args.batch_size),
        max_batch_tokens=int(args.max_batch_tokens),
        amp=str(args.amp),
        supervised_learning_rate=float(args.supervised_learning_rate),
        supervised_min_learning_rate=float(args.supervised_min_learning_rate),
        pretrain_stage_lr_scale=float(args.pretrain_stage_lr_scale),
        raw_objective_mix=str(args.raw_objective_mix),
        health_weight=float(args.health_weight),
        health_max_penalty=float(args.health_max_penalty),
        health_probe_limit=int(args.health_probe_limit),
        rehearsal_examples=int(args.rehearsal_examples),
        dialogue_duplicate_cap=int(args.dialogue_duplicate_cap),
        difficulty_warmup_epochs=int(args.difficulty_warmup_epochs),
        generation_repetition_penalty=float(args.generation_repetition_penalty),
        generation_no_repeat_ngram=int(args.generation_no_repeat_ngram),
    )
    validate_config(config)
    return config


def validate_config(config: TrainerConfig) -> None:
    integer_positive = {
        "epochs": config.epochs,
        "gradient_accumulation": config.gradient_accumulation,
        "source_max_length": config.source_max_length,
        "target_max_length": config.target_max_length,
        "embedding_max_length": config.embedding_max_length,
        "raw_max_length": config.raw_max_length,
        "patience": config.patience,
        "min_task_samples": config.min_task_samples,
        "curriculum_min_task_samples": config.curriculum_min_task_samples,
        "tokenizer_vocab_size": config.tokenizer_vocab_size,
        "tokenizer_min_frequency": config.tokenizer_min_frequency,
        "glove_batch_size": config.glove_batch_size,
        "raw_min_chars": config.raw_min_chars,
        "raw_chunk_chars": config.raw_chunk_chars,
        "batch_size": config.batch_size,
        "max_batch_tokens": config.max_batch_tokens,
    }
    for name, value in integer_positive.items():
        if value <= 0:
            raise LantraTrainingError(f"{name} must be > 0, got {value}.")
    nonnegative = {
        "glove_epochs": config.glove_epochs,
        "glove_max_tokens": config.glove_max_tokens,
        "raw_pretrain_epochs": config.raw_pretrain_epochs,
        "raw_segments_per_epoch": config.raw_segments_per_epoch,
        "raw_max_segments": config.raw_max_segments,
        "warmup_steps": config.warmup_steps,
        "max_eval_records": config.max_eval_records,
        "generation_eval_records": config.generation_eval_records,
        "log_every": config.log_every,
        "checkpoint_every_steps": config.checkpoint_every_steps,
        "curriculum_2a_epochs": config.curriculum_2a_epochs,
        "curriculum_2b_epochs": config.curriculum_2b_epochs,
        "curriculum_2c_epochs": config.curriculum_2c_epochs,
        "health_probe_limit": config.health_probe_limit,
        "rehearsal_examples": config.rehearsal_examples,
        "dialogue_duplicate_cap": config.dialogue_duplicate_cap,
        "difficulty_warmup_epochs": config.difficulty_warmup_epochs,
        "generation_no_repeat_ngram": config.generation_no_repeat_ngram,
    }
    for name, value in nonnegative.items():
        # raw_segments_per_epoch == -1 is the documented "auto" setting.
        if value < (-1 if name == "raw_segments_per_epoch" else 0):
            raise LantraTrainingError(f"{name} cannot be negative.")
    if config.learning_rate <= 0.0 or config.glove_learning_rate <= 0.0:
        raise LantraTrainingError("learning rates must be > 0.")
    if not (0.0 <= config.min_learning_rate <= config.learning_rate):
        raise LantraTrainingError("min_learning_rate must be between 0 and learning_rate.")
    if config.supervised_learning_rate <= 0.0 or not (0.0 <= config.supervised_min_learning_rate <= config.supervised_learning_rate):
        raise LantraTrainingError("supervised learning rates must satisfy 0 <= min <= peak and peak > 0.")
    if not (0.0 < config.pretrain_stage_lr_scale <= 1.0):
        raise LantraTrainingError("pretrain_stage_lr_scale must be in (0, 1].")
    if config.amp not in {"auto", "bf16", "off"}:
        raise LantraTrainingError("amp must be one of auto, bf16, off.")
    if config.health_weight < 0.0 or not (0.0 <= config.health_max_penalty <= 1.0):
        raise LantraTrainingError("health_weight must be >= 0 and health_max_penalty within [0, 1].")
    if config.generation_repetition_penalty < 1.0:
        raise LantraTrainingError("generation_repetition_penalty must be >= 1.0.")
    try:
        objectives.parse_objective_mix(config.raw_objective_mix)
    except ValueError as exc:
        raise LantraTrainingError(f"Invalid --raw-objective-mix: {exc}") from exc
    if config.weight_decay < 0.0:
        raise LantraTrainingError("weight_decay cannot be negative.")
    if config.clip_grad <= 0.0:
        raise LantraTrainingError("clip_grad must be > 0.")
    if not (0.0 <= config.label_smoothing < 1.0):
        raise LantraTrainingError("label_smoothing must be >= 0 and < 1.")
    if config.min_delta < 0.0:
        raise LantraTrainingError("min_delta cannot be negative.")
    if config.embedding_margin <= 0.0 or config.reranking_margin <= 0.0:
        raise LantraTrainingError("Pairwise margins must be > 0.")
    if not (0.0 <= config.raw_validation_fraction < 0.5):
        raise LantraTrainingError("raw_validation_fraction must be >= 0 and < 0.5.")
    if not (0.0 <= config.raw_test_fraction < 0.5):
        raise LantraTrainingError("raw_test_fraction must be >= 0 and < 0.5.")
    if config.raw_validation_fraction + config.raw_test_fraction >= 1.0:
        raise LantraTrainingError("raw_validation_fraction + raw_test_fraction must be < 1.0.")
    if not (0.0 < config.raw_corruption_probability < 1.0):
        raise LantraTrainingError("raw_corruption_probability must be > 0 and < 1.")
    if config.raw_chunk_chars < config.raw_min_chars:
        raise LantraTrainingError("raw_chunk_chars must be >= raw_min_chars.")
    if 0 < config.max_eval_records < len(SUPPORTED_TASKS) and config.require_all_supervised_tasks:
        raise LantraTrainingError(
            f"When requiring all tasks, max_eval_records must be 0 or >= {len(SUPPORTED_TASKS)}."
        )


def build_report(
    *,
    run_id: str,
    started_at: str,
    elapsed_seconds: float,
    config: TrainerConfig,
    dataset: Optional[DatasetSplit],
    raw_corpus: RawCorpus,
    glove_asset: Optional[GloveAsset],
    tokenizer: LanguageTokenizer,
    device: str,
    training_result: Mapping[str, Any],
    supervised_coverage: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    tokenizer_stats = tokenizer.stats().to_dict() if hasattr(tokenizer, "stats") else {}
    dataset_payload: Optional[Dict[str, Any]] = None
    if dataset is not None:
        dataset_payload = {
            "files": list(dataset.files),
            "fingerprint_sha256": dataset.fingerprint,
            "duplicates_removed": dataset.duplicate_count,
            "counts": dataset.counts(),
            "coverage": dict(supervised_coverage or {}),
        }
    return {
        "schema": "slai.lantra.training-report.v4",
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": utc_now(),
        "elapsed_seconds": elapsed_seconds,
        "status": "completed",
        "trainer": {
            "module": "train_lantra",
            "training_pipeline": [
                "phase_0_bpe_tokenizer",
                "phase_1_glove_semantic_bootstrap",
                "phase_2a_raw_plus_knowledge_denoising",
                "phase_2b_retrieval_representation_learning",
                "phase_2c_validated_factual_reasoning_curriculum",
                "phase_2d_optional_offline_perception_filtering",
                "phase_3_real_supervised_specialization",
                "final_heldout_evaluation",
            ],
            "direct_third_party_imports": [],
            "slai_components": [
                "src.agents.language.modules.language_tokenizer.LanguageTokenizer",
                "src.agents.language.modules.language_transformer.LanguageTransformer",
                "logs.logger",
            ],
            "transitive_runtime_note": (
                "LanguageTransformer/LanguageTokenizer retain SLAI's own PyTorch/regex dependencies; "
                "this trainer does not import those packages directly."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "device": device,
        },
        "config": config.to_dict(),
        "objective_contract": OBJECTIVE_CONTRACT,
        "supervised_dataset": dataset_payload,
        "raw_corpus": raw_corpus.to_dict(),
        "glove": glove_asset.to_dict() if glove_asset is not None else None,
        "tokenizer": tokenizer_stats,
        "training": dict(training_result),
    }


def evaluate_local_checkpoint(config: TrainerConfig) -> int:
    """Evaluate explicit held-out rows without initializing a training run."""
    if not config.init_from or config.retrain_tokenizer:
        raise LantraTrainingError("--evaluate-only requires --init-from and its original tokenizer; do not use --retrain-tokenizer.")
    files = discover_data_files(config.data_paths)
    examples, duplicates, fingerprint = load_examples(files)
    heldout = tuple(example for example in examples if example.split == "test")
    if not heldout:
        raise LantraTrainingError("Evaluation requires explicit independently sourced test records.")
    if any(example.metadata.get("teacher_generated") for example in heldout):
        raise LantraTrainingError("Teacher-generated records cannot be the held-out evaluation set.")
    dataset = DatasetSplit(train=(), validation=(), test=heldout, files=tuple(str(path) for path in files),
                           fingerprint=fingerprint, duplicate_count=duplicates)
    tokenizer = initialize_tokenizer(config, dataset, ())
    device = resolve_device(config.device)
    model = initialize_model(config, tokenizer, device)
    metrics = evaluate(model, tokenizer, heldout, config, device, include_generation_metrics=True)
    report_path = Path(config.report_dir) / "lantra_heldout_evaluation.json"
    atomic_json_write(report_path, {"checkpoint": config.init_from, "checkpoint_sha256": sha256_file(Path(config.init_from)),
        "dataset_fingerprint": fingerprint, "test_records": len(heldout), "metrics": metrics})
    PRINTER.pretty("LANTRA HELD-OUT EVALUATION", {"report": str(report_path), "metrics": metrics}, "success")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_logging()
    started_clock = time.perf_counter()
    started_at = utc_now()
    run_id = safe_run_id()

    try:
        args = parse_args(argv)
        config = config_from_args(args)
        if args.evaluate_only:
            return evaluate_local_checkpoint(config)

        state_path = Path(config.continual_state_path)
        state_was_new = not state_path.is_file()
        continual_state = load_continual_state(state_path)
        auto_resumed = False
        if config.init_from is None and config.auto_resume:
            resume_checkpoint = discover_resume_checkpoint(Path(config.output_dir), continual_state, config)
            if resume_checkpoint is not None:
                mismatches = checkpoint_recommendation_mismatches(resume_checkpoint, config)
                if mismatches:
                    # The analyzer recommendation is authoritative for a new architecture.
                    # Do not resume incompatible weights, and do not reuse the old model's
                    # processed-library ledger: the fresh model must see the corpus itself.
                    profile_name = str(config.recommended_profile.get("name") or "recommended profile")
                    LOGGER.warning(
                        "Skipping incompatible continual checkpoint %s for %s. "
                        "Starting a fresh model and replaying the raw corpus. Mismatches: %s",
                        resume_checkpoint,
                        profile_name,
                        mismatches,
                    )
                    PRINTER.status(
                        "LANTRA RESUME",
                        f"Old checkpoint is incompatible with {profile_name}; starting fresh.",
                        "warning",
                    )
                    continual_state = _reset_continual_state_for_fresh_architecture(continual_state)
                    state_was_new = True
                else:
                    config = dataclasses.replace(config, init_from=str(resume_checkpoint))
                    auto_resumed = True
                    LOGGER.info("Continual LANTRA resume checkpoint selected: %s", resume_checkpoint)
                    PRINTER.status("LANTRA RESUME", f"Continuing from {resume_checkpoint}", "success")

        if config.init_from and config.retrain_tokenizer:
            raise LantraTrainingError(
                "Tokenizer retraining is incompatible with checkpoint continuation because token IDs may change. "
                "Disable --retrain-tokenizer or start fresh with --no-auto-resume and no --init-from."
            )

        seed_runtime(config.seed)

        # --------------------------------------------------------------
        # Discover raw corpus and normalized supervised/curriculum data.
        # --------------------------------------------------------------
        supervised_files = discover_data_files(config.data_paths)
        needs_raw_corpus = config.raw_pretrain_epochs > 0 or config.retrain_tokenizer
        if needs_raw_corpus:
            validate_curriculum_manifest_compatibility(supervised_files, config)
        if needs_raw_corpus:
            discovered_raw_files = discover_raw_text_files(config.raw_text_paths)
            raw_files = discovered_raw_files
            if config.incremental_library:
                raw_files, refreshed_cache, processed_hashes = inventory_raw_files(
                    discovered_raw_files, continual_state
                )
                continual_state["file_cache"] = refreshed_cache

                # Migration rule: when this upgraded trainer finds an existing checkpoint but no
                # prior continual-state ledger, treat the library already present on disk as the
                # checkpoint's baseline. This prevents an accidental full-corpus replay on the
                # first continual run. Only files added/changed after this baseline are trained.
                if state_was_new and auto_resumed:
                    checkpoint_mtime_ns = Path(str(config.init_from)).stat().st_mtime_ns
                    baseline_hashes = {
                        str(item.get("sha256"))
                        for item in refreshed_cache.values()
                        if (
                            isinstance(item, Mapping)
                            and item.get("sha256")
                            and int(item.get("mtime_ns", 0)) <= checkpoint_mtime_ns
                        )
                    }
                    processed_hashes.update(baseline_hashes)
                    continual_state["processed_source_hashes"] = sorted(processed_hashes)
                    continual_state["migration_baseline_created_at"] = utc_now()
                    continual_state["migration_baseline_checkpoint"] = config.init_from
                    save_continual_state(state_path, continual_state)
                    raw_files = [
                        path for path in raw_files
                        if refreshed_cache.get(str(path.resolve()), {}).get("sha256") not in baseline_hashes
                    ]
                    LOGGER.info(
                        "Created continual-training baseline from %d files at/before checkpoint mtime; %d newer/changed files remain for this run.",
                        len(baseline_hashes), len(raw_files),
                    )
                    PRINTER.status(
                        "LANTRA CONTINUAL",
                        f"Baseline recorded for {len(baseline_hashes)} historical library files; {len(raw_files)} newer/changed files selected.",
                        "success",
                    )
                else:
                    LOGGER.info(
                        "Continual raw discovery: discovered=%d new_or_changed=%d already_processed=%d",
                        len(discovered_raw_files), len(raw_files), len(processed_hashes),
                    )

            raw_corpus = load_raw_corpus(raw_files, config) if raw_files else empty_raw_corpus()
            raw_corpus = write_raw_corpus_manifest(raw_corpus, Path(config.report_dir), run_id)
            LOGGER.info("LANTRA raw/document corpus files selected this run: %s", list(raw_corpus.files))
            if raw_corpus.segments:
                PRINTER.pretty("LANTRA RAW CORPUS", raw_corpus.to_dict(), "success")
            else:
                PRINTER.status(
                    "LANTRA RAW",
                    "No raw-text corpus found; raw-text pretraining will be skipped.",
                    "info",
                )
        else:
            raw_files = []
            raw_corpus = empty_raw_corpus()
            PRINTER.status(
                "LANTRA RAW",
                "Raw corpus ingestion skipped because --raw-pretrain-epochs=0 and tokenizer retraining is disabled.",
                "info",
            )

        dataset: Optional[DatasetSplit] = None
        phase_plan: Optional[LantraPhasePlan] = None
        phase_datasets: Dict[str, Optional[DatasetSplit]] = {
            "2a": None,
            "2b": None,
            "2c": None,
            "3": None,
        }
        curriculum_coverage: Dict[str, Any] = {}
        supervised_coverage: Optional[Dict[str, Any]] = None
        cross_phase_split_validation: Dict[str, Any] = {
            "status": "not_applicable",
            "reason": "curriculum or raw corpus not loaded",
        }

        data_hygiene: Dict[str, Any] = {}
        templated_findings: Mapping[str, Any] = {}
        if supervised_files:
            LOGGER.info("LANTRA task/curriculum data files: %s", [str(path) for path in supervised_files])
            examples, duplicate_count, fingerprint = load_examples(supervised_files)
            # Remove statistically detected filler sentences (e.g. "...the part that matters most to you.")
            # and cap identical replies BEFORE splitting, so no split ever sees them.
            examples, dialogue_audit, templated_findings = objectives.audit_dialogue_examples(
                examples, duplicate_cap=config.dialogue_duplicate_cap,
            )
            data_hygiene = dialogue_audit.to_dict()
            if dialogue_audit.stripped_examples or dialogue_audit.dropped_examples or dialogue_audit.capped_duplicates:
                fingerprint = hashlib.sha256(
                    f"{fingerprint}|{json.dumps(data_hygiene, sort_keys=True)}".encode("utf-8")
                ).hexdigest()
                LOGGER.warning(
                    "Dialogue data hygiene: stripped filler from %d examples, dropped %d, capped %d duplicate replies. "
                    "Filler sentences: %s",
                    dialogue_audit.stripped_examples,
                    dialogue_audit.dropped_examples,
                    dialogue_audit.capped_duplicates,
                    [item.get("sentence") for item in dialogue_audit.templated_sentences][:5],
                )
            if not examples:
                raise LantraTrainingError("No training examples remain after dialogue data hygiene.")
            dataset = split_examples(
                examples,
                validation_fraction=config.validation_fraction,
                test_fraction=config.test_fraction,
                seed=config.seed,
                files=supervised_files,
                fingerprint=fingerprint,
                duplicate_count=duplicate_count,
            )
            try:
                phase_plan = partition_lantra_dataset(dataset)
                for phase in ("2a", "2b", "2c"):
                    partition = phase_plan.partition(phase)
                    phase_datasets[phase] = dataset_from_phase_partition(partition, dataset)
                    if config.curriculum_enabled:
                        curriculum_coverage[phase] = validate_phase_coverage(
                            partition,
                            min_train_samples_per_task=config.curriculum_min_task_samples,
                        )
                    else:
                        curriculum_coverage[phase] = {
                            "status": "disabled",
                            "reason": "agent curriculum disabled",
                            "phase": phase,
                            "counts": partition.counts(),
                        }
                phase_datasets["3"] = dataset_from_phase_partition(phase_plan.phase_3, dataset)
                if config.curriculum_enabled and raw_corpus.documents:
                    cross_phase_split_validation = validate_curriculum_source_splits(
                        phase_plan,
                        {document.document_id: document.split for document in raw_corpus.documents},
                    )
                elif config.curriculum_enabled:
                    cross_phase_split_validation = {
                        "status": "skipped",
                        "reason": "raw denoising corpus was not loaded; no raw/curriculum source overlap to verify",
                    }
                else:
                    cross_phase_split_validation = {
                        "status": "disabled",
                        "reason": "agent curriculum disabled",
                    }
            except LantraPhaseScheduleError as exc:
                raise LantraTrainingError(f"Invalid LANTRA curriculum schedule: {exc}") from exc

            if phase_datasets["3"] is not None:
                supervised_coverage = validate_task_coverage(
                    phase_datasets["3"],
                    config.min_task_samples,
                    require_all_tasks=config.require_all_supervised_tasks,
                )

            PRINTER.pretty(
                "LANTRA DATASET PLAN",
                {
                    "fingerprint_sha256": dataset.fingerprint,
                    "duplicates_removed": dataset.duplicate_count,
                    "all_records": dataset.counts(),
                    "phase_plan": phase_plan.summary(),
                    "curriculum_coverage": curriculum_coverage,
                    "phase_3_coverage": supervised_coverage,
                    "cross_phase_source_split_validation": cross_phase_split_validation,
                    "curriculum_enabled": config.curriculum_enabled,
                },
                "success",
            )
        else:
            PRINTER.status(
                "LANTRA DATA",
                "No supervised/curriculum LANTRA JSONL corpus found; phases 2A-agent/2B/2C/3 will be skipped.",
                "info",
            )

        # --------------------------------------------------------------
        # Phase 0: SLAI BPE tokenizer bootstrap.
        # --------------------------------------------------------------
        tokenizer = initialize_tokenizer(config, dataset, raw_corpus.train_segments)
        device = resolve_device(config.device)
        LOGGER.info("Resolved LANTRA device: %s", device)
        if not str(device).startswith("cuda"):
            LOGGER.warning(
                "Training on %s. An 84M-parameter encoder-decoder is ~10-50x slower on CPU than on a CUDA GPU. "
                "If this machine has an NVIDIA GPU, install a CUDA build of PyTorch (https://pytorch.org/get-started/locally/).",
                device,
            )
        model = initialize_model(config, tokenizer, device)

        resume_checkpoint_path = Path(config.init_from) if config.init_from and not args.weights_only else None
        resume_summary = None
        if resume_checkpoint_path is not None and resume_checkpoint_path.is_file():
            resume_summary = summarize_checkpoint(
                resume_checkpoint_path,
                _load_checkpoint_payload(resume_checkpoint_path),
            )
        supervised_data_newer_than_resume = False
        if resume_summary is not None and supervised_files:
            checkpoint_mtime = resume_summary.mtime_ns
            supervised_data_newer_than_resume = any(
                path.stat().st_mtime_ns > checkpoint_mtime
                for path in supervised_files
                if path.is_file()
            )
        raw_training_pending = bool(raw_corpus.train_segments) and config.raw_pretrain_epochs > 0
        safe_ordered_stage_resume = bool(
            resume_summary is not None
            and not supervised_data_newer_than_resume
            and not raw_training_pending
        )
        resume_stage_rank = resume_summary.stage_rank if resume_summary is not None else 0
        resume_stage_name = resume_summary.stage if resume_summary is not None else ""

        PRINTER.pretty(
            "LANTRA MODEL",
            {
                "device": device,
                "vocab_size": len(tokenizer.vocab),
                "tokenizer_trained": bool(tokenizer.is_trained),
                "model_stats": model.stats().to_dict(),
                "recommended_profile": config.recommended_profile or None,
                "library_analysis": config.library_analysis_path,
                "resume_checkpoint": config.init_from,
                "supported_tasks": list(SUPPORTED_TASKS),
            },
            "success",
        )

        phases: Dict[str, Any] = {
            "phase_0_bpe": {
                "status": "completed",
                "vocab_size": len(tokenizer.vocab),
                "tokenizer_stats": tokenizer.stats().to_dict() if hasattr(tokenizer, "stats") else {},
            }
        }
        glove_asset: Optional[GloveAsset] = None
        # An unchanged compatible checkpoint already represents genuine prior training.
        # This matters for idempotent no-op resumes where every completed ordered
        # stage is intentionally skipped rather than replayed.
        genuine_training_signal = bool(resume_summary is not None and safe_ordered_stage_resume)

        # --------------------------------------------------------------
        # Phase 1: GloVe embedding initialization + semantic distillation.
        # --------------------------------------------------------------
        glove_path = discover_glove_path(config, int(model.config.d_model))
        if config.init_from:
            phases["phase_1_glove"] = {
                "status": "skipped",
                "reason": "checkpoint continuation preserves learned embeddings; GloVe bootstrap is not reapplied",
            }
            PRINTER.status(
                "LANTRA GLOVE",
                "Skipped because model weights were restored from a checkpoint.",
                "info",
            )
        elif glove_path is not None:
            glove_asset = load_glove_asset(
                glove_path,
                tokenizer,
                model_dimension=int(model.config.d_model),
                max_tokens=config.glove_max_tokens,
            )
            initialization = initialize_embeddings_from_glove(model, glove_asset)
            glove_result = semantic_bootstrap_train(
                config,
                tokenizer,
                model,
                glove_asset,
                device,
                run_id,
            )
            phases["phase_1_glove"] = {"initialization": initialization, **glove_result}
            genuine_training_signal = genuine_training_signal or glove_result.get("status") == "completed"
            PRINTER.pretty("LANTRA GLOVE ASSET", glove_asset.to_dict(), "success")
        else:
            phases["phase_1_glove"] = {
                "status": "skipped",
                "reason": "no compatible/configured GloVe resource",
            }
            PRINTER.status("LANTRA GLOVE", "No compatible GloVe bootstrap resource selected.", "info")

        # --------------------------------------------------------------
        # Phase 2A: ordinary raw denoising + knowledge-aware reconstruction.
        # --------------------------------------------------------------
        model, raw_result = raw_text_pretrain(
            config,
            raw_corpus,
            tokenizer,
            model,
            device,
            run_id,
            evaluate_test_split=False,
            resume_checkpoint=(
                resume_checkpoint_path
                if resume_stage_name.startswith("raw_text_denoising_pretraining")
                else None
            ),
        )
        phase_2a_agent: Dict[str, Any]
        if config.curriculum_enabled and safe_ordered_stage_resume and resume_stage_rank >= 40:
            phase_2a_agent = {
                "status": "skipped_resume",
                "reason": "selected checkpoint is from a later ordered phase and input data is unchanged",
            }
        elif config.curriculum_enabled:
            model, phase_2a_agent = train_explicit_stage(
                config,
                phase_datasets["2a"],
                tokenizer,
                model,
                device,
                run_id,
                stage_name="phase_2a_knowledge",
                epochs=config.curriculum_2a_epochs,
                evaluate_test_split=False,
                resume_checkpoint=(
                    resume_checkpoint_path if resume_stage_name == "phase_2a_knowledge" else None
                ),
            )
        else:
            phase_2a_agent = {"status": "skipped", "reason": "agent curriculum disabled"}
        phases["phase_2a"] = {
            "status": (
                "completed"
                if raw_result.get("status") == "completed" or phase_2a_agent.get("status") == "completed"
                else "skipped"
            ),
            "raw_denoising": raw_result,
            "knowledge_aware": phase_2a_agent,
        }
        genuine_training_signal = genuine_training_signal or phases["phase_2a"]["status"] == "completed"

        # --------------------------------------------------------------
        # Phase 2B: retrieval representation learning.
        # --------------------------------------------------------------
        if config.curriculum_enabled and safe_ordered_stage_resume and resume_stage_rank >= 50:
            phase_2b_result = {
                "status": "skipped_resume",
                "reason": "selected checkpoint is from a later ordered phase and input data is unchanged",
            }
        elif config.curriculum_enabled:
            # Stage 2B updates the shared (tied) embeddings through an encoder-only objective. Mixing in
            # continuation examples from the raw corpus keeps the decoder anchored while it runs.
            dataset_2b = phase_datasets["2b"]
            rehearsal = make_rehearsal_examples(
                raw_corpus.train_segments, config.rehearsal_examples, seed=config.seed,
            ) if dataset_2b is not None else []
            if dataset_2b is not None and rehearsal:
                dataset_2b = dataclasses.replace(
                    dataset_2b,
                    train=tuple(dataset_2b.train) + tuple(rehearsal),
                    fingerprint=hashlib.sha256(
                        (dataset_2b.fingerprint + "|rehearsal|" + "|".join(e.example_id for e in rehearsal)).encode("utf-8")
                    ).hexdigest(),
                )
                LOGGER.info("Phase 2B: added %d raw continuation rehearsal examples.", len(rehearsal))
            model, phase_2b_result = train_explicit_stage(
                config,
                dataset_2b,
                tokenizer,
                model,
                device,
                run_id,
                stage_name="phase_2b_retrieval",
                epochs=config.curriculum_2b_epochs,
                evaluate_test_split=False,
                resume_checkpoint=(
                    resume_checkpoint_path if resume_stage_name == "phase_2b_retrieval" else None
                ),
            )
        else:
            phase_2b_result = {"status": "skipped", "reason": "agent curriculum disabled"}
        phases["phase_2b"] = phase_2b_result
        genuine_training_signal = genuine_training_signal or phase_2b_result.get("status") == "completed"

        # --------------------------------------------------------------
        # Phase 2C: validated factual/reasoning curriculum.
        # --------------------------------------------------------------
        if config.curriculum_enabled and safe_ordered_stage_resume and resume_stage_rank >= 55:
            phase_2c_result = {
                "status": "skipped_resume",
                "reason": "selected checkpoint is from a later ordered phase and input data is unchanged",
            }
        elif config.curriculum_enabled:
            model, phase_2c_result = train_explicit_stage(
                config,
                phase_datasets["2c"],
                tokenizer,
                model,
                device,
                run_id,
                stage_name="phase_2c_reasoning",
                epochs=config.curriculum_2c_epochs,
                evaluate_test_split=False,
                resume_checkpoint=(
                    resume_checkpoint_path if resume_stage_name == "phase_2c_reasoning" else None
                ),
            )
        else:
            phase_2c_result = {"status": "skipped", "reason": "agent curriculum disabled"}
        phases["phase_2c"] = phase_2c_result
        genuine_training_signal = genuine_training_signal or phase_2c_result.get("status") == "completed"

        # --------------------------------------------------------------
        # Phase 2D: optional frozen Perception participation.
        # --------------------------------------------------------------
        perception_records = phase_plan.perception_offline_records if phase_plan is not None else 0
        if perception_records > 0 and config.curriculum_enabled:
            phases["phase_2d"] = {
                "status": "completed",
                "mode": "offline_perception_filtering_only",
                "records": perception_records,
                "optimizer_updates": 0,
                "representation_distillation": False,
                "note": (
                    "Frozen Perception representations were used by build_lantra_curriculum.py to "
                    "filter/annotate Phase 2B hard negatives. No unvalidated LANTRA distillation loss is fabricated."
                ),
            }
        else:
            phases["phase_2d"] = {
                "status": "skipped",
                "reason": "no Perception-filtered curriculum records",
            }

        # --------------------------------------------------------------
        # Phase 3: real supervised specialization only.
        # --------------------------------------------------------------
        phase_3_result: Dict[str, Any]
        resume_completed_supervised = bool(
            safe_ordered_stage_resume
            and resume_stage_name == "supervised"
            and resume_summary is not None
            and resume_summary.status == "final_best"
        )
        if phase_datasets["3"] is not None and resume_completed_supervised:
            phase_3_result = {
                "status": "already_completed",
                "reason": "selected final supervised checkpoint matches unchanged input data",
                "checkpoint": str(resume_checkpoint_path),
                "test": None,
            }
            genuine_training_signal = True
        elif phase_datasets["3"] is not None:
            health_context = build_health_context(
                phase_datasets["3"], config, templated=tuple(templated_findings),
            )
            if health_context is None:
                LOGGER.warning("No generation-health context available; checkpoint selection uses validation loss only.")
            model, phase_3_result = train_explicit_stage(
                config,
                phase_datasets["3"],
                tokenizer,
                model,
                device,
                run_id,
                stage_name="supervised",
                epochs=config.epochs,
                evaluate_test_split=True,
                resume_checkpoint=(
                    resume_checkpoint_path if resume_stage_name == "supervised" else None
                ),
                health=health_context,
            )
            genuine_training_signal = True
        else:
            phase_3_result = {
                "status": "skipped",
                "reason": "no non-synthetic supervised task corpus",
            }
        phases["phase_3"] = phase_3_result

        if not genuine_training_signal:
            raise LantraTrainingError(
                "LANTRA found a valid BPE tokenizer but no genuine model-training signal. "
                "Provide/restore a compatible GloVe JSON, add raw text, build an agent curriculum, "
                "or add real supervised task data. BPE vocabulary alone does not train Transformer weights."
            )

        # --------------------------------------------------------------
        # Final held-out evaluation. No intermediate curriculum stage sees test.
        # --------------------------------------------------------------
        final_evaluation: Dict[str, Any] = {
            "policy": "test_splits_deferred_until_training_sequence_complete",
            "raw_denoising_test_loss": None,
            "curriculum": {},
            "phase_3": phase_3_result.get("test") if isinstance(phase_3_result, Mapping) else None,
        }
        if raw_corpus.test_segments:
            final_evaluation["raw_denoising_test_loss"] = evaluate_raw_pretraining(
                model,
                tokenizer,
                raw_corpus.test_segments,
                config,
                device,
            )
        if config.curriculum_enabled:
            for phase in ("2a", "2b", "2c"):
                phase_dataset = phase_datasets[phase]
                if phase_dataset is None or not phase_dataset.test:
                    continue
                final_evaluation["curriculum"][phase] = evaluate(
                    model,
                    tokenizer,
                    phase_dataset.test,
                    config,
                    device,
                    include_generation_metrics=False,
                )

        curriculum_completed = any(
            result.get("status") == "completed"
            for result in (phase_2a_agent, phase_2b_result, phase_2c_result)
        )

        if phase_3_result.get("status") == "already_completed":
            final_checkpoint = str(phase_3_result["checkpoint"])
            mode = "resumed_completed_supervised_checkpoint"
        elif phase_3_result.get("status") == "completed":
            final_checkpoint = str(phase_3_result["checkpoints"]["final"])
            mode = (
                "evolved_curriculum_with_supervised_specialization"
                if curriculum_completed
                else "staged_with_supervised_specialization"
            )
        else:
            final_path = Path(config.output_dir) / f"lantra_{run_id}.pt"
            final_checkpoint = save_phase_checkpoint(
                model,
                None,
                final_path,
                run_id=run_id,
                phase="evolved_pretraining_final",
                metadata={
                    "phases": phases,
                    "phase_plan": phase_plan.summary() if phase_plan is not None else None,
                    "final_evaluation": final_evaluation,
                    "capability_note": (
                        "No real non-synthetic Phase 3 corpus was supplied. The checkpoint contains "
                        "bootstrap/raw and/or validated agent curriculum training, not full supervised specialization."
                    ),
                },
            )
            mode = (
                "evolved_curriculum_pretraining_only"
                if curriculum_completed
                else "bootstrap_pretraining_only"
            )

        training_result: Dict[str, Any] = {
            "mode": mode,
            "phase_plan": phase_plan.summary() if phase_plan is not None else None,
            "phases": phases,
            "final_evaluation": final_evaluation,
            "final_checkpoint": final_checkpoint,
            "data_hygiene": data_hygiene,
            "model_stats": model.stats().to_dict(),
            "continual_training": {
                "state_path": str(state_path),
                "auto_resumed": auto_resumed,
                "resume_checkpoint": config.init_from,
                "incremental_library": config.incremental_library,
            },
        }

        # Commit continual state only after a successful training sequence. A source
        # file is marked consumed only when its complete retained training split was
        # actually visited and the raw loading cap did not truncate the corpus.
        if config.incremental_library:
            processed_hashes = {
                str(value) for value in continual_state.get("processed_source_hashes", []) if value
            }
            full_raw_coverage = (
                raw_result.get("status") == "completed"
                and bool(raw_result.get("full_train_split_covered_each_epoch"))
                and not bool(raw_corpus.segment_cap_applied)
            )
            if full_raw_coverage:
                processed_hashes.update(successful_corpus_source_hashes(raw_corpus))
            elif raw_corpus.files:
                LOGGER.warning(
                    "New raw files were not marked fully consumed because the run did not cover every retained train segment "
                    "or raw_max_segments truncated the corpus. They remain eligible for the next continual run."
                )
            continual_state.update({
                "processed_source_hashes": sorted(processed_hashes),
                "last_checkpoint": str(final_checkpoint),
                "last_dataset_fingerprint": dataset.fingerprint if dataset is not None else None,
                "last_raw_corpus_fingerprint": raw_corpus.fingerprint,
                "last_run_id": run_id,
                "library_analysis_path": config.library_analysis_path,
                "recommended_profile": config.recommended_profile,
            })
            save_continual_state(state_path, continual_state)

        elapsed = time.perf_counter() - started_clock
        report_coverage: Dict[str, Any] = {
            "curriculum": curriculum_coverage,
            "phase_3": supervised_coverage,
            "cross_phase_source_split_validation": cross_phase_split_validation,
            "phase_plan": phase_plan.summary() if phase_plan is not None else None,
        }
        report = build_report(
            run_id=run_id,
            started_at=started_at,
            elapsed_seconds=elapsed,
            config=config,
            dataset=dataset,
            raw_corpus=raw_corpus,
            glove_asset=glove_asset,
            tokenizer=tokenizer,
            device=device,
            training_result=training_result,
            supervised_coverage=report_coverage,
        )
        report_path = Path(config.report_dir) / f"lantra_training_{run_id}.json"
        atomic_json_write(report_path, report)

        PRINTER.pretty(
            "LANTRA COMPLETE",
            {
                "run_id": run_id,
                "elapsed_seconds": round(elapsed, 3),
                "mode": training_result["mode"],
                "final_checkpoint": training_result["final_checkpoint"],
                "report": str(report_path),
                "phases": {
                    name: result.get("status", "completed") if isinstance(result, Mapping) else "completed"
                    for name, result in phases.items()
                },
            },
            "success",
        )
        LOGGER.info("LANTRA evolved staged training completed successfully: %s", final_checkpoint)
        return 0

    except LantraTrainingError as exc:
        LOGGER.error("LANTRA training configuration/data failure: %s", exc)
        PRINTER.status("LANTRA", str(exc), "error")
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("LANTRA training interrupted by user.")
        PRINTER.status("LANTRA", "Training interrupted; phase checkpoints are retained when available.", "warning")
        return 130
    except Exception as exc:
        LOGGER.exception("Unexpected LANTRA training failure: %s", exc)
        PRINTER.pretty(
            "LANTRA FAILURE",
            {
                "exception": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "error",
        )
        return 1

if __name__ == "__main__":
    raise SystemExit(main())