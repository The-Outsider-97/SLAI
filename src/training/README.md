# SLAI LANTRA Training Enrichment

`src/training/` is an offline integration layer between LANTRA training and SLAI's existing Knowledge, Reasoning, and Perception agents. It does **not** reimplement retrieval, ontology management, reasoning, validation, perception encoders, checkpointing, or LANTRA's document extractors.

## Boundary

```text
data/library + configured corpus paths
        │
        ▼
train_lantra.py canonical discovery/extraction/chunking
        │
        ▼
source-document split assignment (before enriched examples)
        │
        ├───────────────┬──────────────────┐
        ▼               ▼                  ▼
 KnowledgeAgent   ReasoningAgent    PerceptionAgent (optional)
 retrieval        validation        frozen text representation
 ontology         forward chain     semantic-hardness filter
        │               │                  │
        └───────────────┴──────────────────┘
                        │
                        ▼
             LantraCurriculumBuilder
                        │
                        ▼
data/processed/lantra/agent_enriched/
  ├── phase_2a_generation.jsonl
  ├── phase_2b_embedding.jsonl
  ├── phase_2b_reranking.jsonl
  ├── phase_2c_generation.jsonl
  ├── phase_2c_classification.jsonl
  └── manifest.json
                        │
                        ▼
                  train_lantra.py
```

All emitted JSONL records use the existing LANTRA task enum: `generation`, `classification`, `embedding`, or `reranking`. No new task identifier is required.

## Intended phases

- **2A** — ordinary raw denoising remains in `train_lantra.py`; this builder adds ontology-aware span/relation reconstruction as compatible `generation` examples.
- **2B** — KnowledgeAgent mines same-split hard negatives for LANTRA's existing `embedding` and `reranking` objectives.
- **2C** — ontology facts are admitted to factual/reasoning examples only after ReasoningAgent's public validation contract accepts them. Configured forward-chaining rules may add validated inferred conclusions; if no applicable rules exist, no inference examples are fabricated.
- **2D (optional)** — a restored PerceptionAgent checkpoint can filter hard negatives using frozen text representations. The current `train_lantra.py` has no teacher-representation loss, so this package does **not** pretend to perform representation distillation. Teacher similarity is recorded as metadata and used only for curriculum acceptance.
- **3** — existing real supervised specialization remains owned by `train_lantra.py`.

## Leakage prevention

The builder assigns complete source documents to `train`, `validation`, or `test` **before** creating derived examples. Every record contains explicit `split` and `metadata.source_document_ids`.

Pairwise retrieval examples are accepted only when anchor, positive, and negative documents belong to the same partition. Global exact segment deduplication prevents repeated boilerplate from surviving in multiple partitions.

This is important because `train_lantra.py` currently splits ordinary supervised records at example level when no explicit split is supplied. The generated records therefore always carry explicit group-safe splits.

## Quality policy

`TrainingQualityGate` validates every generated record by calling the active `train_lantra.normalize_record()` implementation. The trainer remains the schema authority.

The gate rejects:

- unsupported task schemas;
- missing/invalid explicit splits;
- cross-split source-document references;
- exact duplicate curriculum payloads;
- over-sized records;
- reasoning-gold examples that are not fully validated;
- reasoning-negative examples that are not fully validated as unsupported.

Reasoning status is fail-closed for gold supervision. `partial`, `failed`, `indeterminate`, conflicts, and degraded validation do not become positive labels.

## Run

From the SLAI repository root:

```powershell
py build_lantra_curriculum.py
```

Useful pilot run:

```powershell
py build_lantra_curriculum.py --max-documents 250 --max-segments 5000 --max-retrieval-pairs 1000 --force
```

Inspect source partitioning without constructing agents or writing output:

```powershell
py build_lantra_curriculum.py --dry-run
```

Enable Perception only with a known SLAI checkpoint version:

```powershell
py build_lantra_curriculum.py `
  --enable-perception `
  --perception-checkpoint-version <CHECKPOINT_VERSION>
```

The Perception adapter calls `PerceptionAgent.restore_checkpoint(version, verify_integrity=True)`. It does not accept arbitrary weight-file paths or heuristic parameter conversion.

## Integration with the current trainer

The output directory is under `data/processed/lantra/`, which is already one of `train_lantra.py`'s default supervised discovery roots. Therefore the current trainer can consume the generated JSONL files without task-enum changes.

`train_lantra.py` is stage-aware: `partition_lantra_dataset` routes records by `metadata.curriculum_phase` into phases 2A/2B/2C and the supervised stage 3, so dialogue data (stage 3) is never mixed into the retrieval stage.

## Modules

| Module | Responsibility |
|---|---|
| `enrichment_contracts.py` | typed data/config contracts and deterministic IDs |
| `lantra_corpus.py` | the single, torch-free authority for raw corpus discovery, streaming extraction, normalisation, segmentation and bounded segment selection (used by the analyzer, the curriculum builder and `train_lantra.py`) |
| `source_adapter.py` | translate `lantra_corpus` output into curriculum contracts |
| `knowledge_adapter.py` | index canonical segments, ontology lookup, hard-negative mining |
| `reasoning_adapter.py` | fail-closed fact validation and optional public forward chaining |
| `perception_adapter.py` | optional frozen representation scoring from restored checkpoint |
| `training_quality_gate.py` | trainer-schema validation, leakage and duplicate guards |
| `curriculum_builder.py` | phase construction, coverage policy, atomic artifact writing |

## Memory model (large libraries)

The library can contain single text files of more than a gigabyte, so nothing in the pipeline may hold a whole file or the whole corpus as strings:

- `lantra_corpus.iter_text_file_parts` streams plain-text files in 8 MiB pieces, normalises line by line (byte-for-byte what `_normalize_document_text` produced for ordinary files) and emits *logical documents* of about 4 million characters, cut at paragraph breaks. A normal book stays one document, so its id and split are unchanged; a 1.2 GiB file becomes a few hundred documents. The cut points depend only on file content, so the curriculum builder and the trainer always obtain identical documents, identical `document_id`s and identical splits.
- The curriculum keeps only a 131,072-character head of every document in memory and in the prepared cache (`SourceDocument.text`); hashes, ids and `character_count` always describe the complete text. Everything downstream (segments, topic detection, teacher prompts) only reads the opening of a document.
- `train_lantra.load_raw_corpus` streams documents, segments them immediately and feeds a `BoundedSegmentSelector`, which keeps exactly the `raw_max_segments` best-ranked unique segments (identical to "deduplicate everything, sort, truncate") using memory proportional to the cap, not to the library.
- A `MemoryError` is never swallowed any more: it aborts the run instead of silently dropping a file.

Measured on synthetic data: a 200 MB single file loads in under a minute with ~380 MB peak memory; `tests/test_lantra_corpus_streaming.py` checks equivalence with the previous behaviour, chunk-boundary edge cases, bounded memory and curriculum/trainer split agreement.

## Reproducibility and caching

The manifest fingerprints:

- source file SHA-256 values;
- curriculum configuration;
- training-layer code/config resources;
- Knowledge/Reasoning resources;
- configured ontology DB where discoverable;
- Perception agent/checkpoint metadata when enabled.

A matching manifest is reused only when each recorded artifact still matches its SHA-256. Use `--force` to rebuild intentionally.

## Conversation teacher, tutor and the trainer (v4)

Why the model answered "...the part that matters most to you.", "the team! how can i help..." and later `meta meta meta`:
the only dialogue corpus was 74 scenarios padded with context-free filler sentences, the document teacher accepted
zero records (everything but verbatim extracts needed human review), the trainer ran batch size 1 with plain argmax
decoding, and checkpoints were chosen by validation loss alone, which a model that loops can still win.

### What now produces dialogue data

| Piece | Role |
|---|---|
| `configs/lantra_dialogue_taxonomy.yaml` | persona, style rules, 20 conversation families, gold dialogues (77 train / 20 validation / 20 test) and probe prompts |
| `dialogue_teacher.py` | teacher generation with a deterministic gate (style, anti-filler budget, duplicates, loops), an independent critic from a *different* provider, and a repair loop |
| `supervised_llm_builder.py` | document-grounded tasks, certified per task by automatic checks instead of waiting for a human |
| `lantra_teacher.py` | `status`, `smoke`, `plan`, `dialogue`, `tutor`, `review` |
| `response_quality.py` (`src/utils/helpers`) | statistical filler detection, loop/echo detection, generation-health score shared by teacher, trainer and runtime |

Held-out validation and test dialogues come **only** from the hand-written gold set, never from the teacher.
Probe prompts are split by hash into `tutor` probes (the teacher may write corrected replies for them) and `monitor`
probes (never trained on; they are the trainer's checkpoint-selection probe).

### Trainer changes (`train_lantra.py`, `lantra_objectives.py`)

* batched, padding-masked training and evaluation (`--batch-size`, `--max-batch-tokens`, bf16 on CUDA with `--amp`);
  `--gradient-accumulation` now means *examples per optimizer step* (default 32);
* raw pretraining mixes continuation, span infilling and denoising (`--raw-objective-mix`) instead of pure copy-denoising;
* dialogue data hygiene before splitting: statistically detected filler sentences are stripped and identical replies capped
  (`--dialogue-duplicate-cap`); the audit is stored in the report under `data_hygiene`;
* stage 2B (encoder-only objective on tied embeddings) rehearses raw continuation examples (`--rehearsal-examples`);
* per-stage learning rates (`--supervised-learning-rate`, `--pretrain-stage-lr-scale`) and a dialogue difficulty ladder
  (`--difficulty-warmup-epochs`);
* **checkpoint selection = validation loss + `--health-weight` x generation-health penalty.** Every epoch the model answers
  the validation dialogues and monitor probes; one canned answer, loops or empty replies make the epoch lose. If no epoch is
  healthy the trainer says so loudly instead of silently shipping a collapsed model.

### Retraining loop

```powershell
py lantra_teacher.py smoke                       # which providers work
py lantra_teacher.py plan                        # quotas per family (boosted by the student's weak families)
py lantra_teacher.py dialogue                    # gold + gated, critiqued teacher dialogues
py build_lantra_curriculum.py                    # document-grounded curriculum
py train_lantra.py --raw-pretrain-epochs 2       # trains, selects by health-penalised objective
py diagnose_lantra_response.py --probe           # student answers every probe alone -> failures + per-family rates
py lantra_teacher.py tutor artifacts/lantra_review/student_failures.jsonl
py lantra_teacher.py plan                        # now shows boosted quotas; run `dialogue` again, retrain, repeat
```

Point `lantra_runtime.checkpoint_path` in `language_config.yaml` at the new `lantra_<run id>.pt`. The runtime now prefers that
local file (`prefer_local_checkpoint: true`) instead of silently loading an older hub file, decodes with a repetition penalty
and no-repeat n-grams, and the NLG engine rejects looping, echoing or repeated candidates before they are shown.

Tests: `py -m unittest tests.test_lantra_dialogue_teacher tests.test_lantra_supervised_teacher tests.test_lantra_objectives tests.test_lantra_corpus_streaming -v`
(no torch needed) and `py -m unittest tests.test_lantra_training_smoke -v` (torch; tiny model, seconds on CPU).

## Domain surrogate and uncertainty models

Offline training for the STEM DomainSurrogate / DomainUncertaintyModel pairs is
separate from the LANTRA pipeline above: run `train_domain_models.py` and see
[`domain_models/README.md`](domain_models/README.md). It is experimental and
releases nothing automatically.
