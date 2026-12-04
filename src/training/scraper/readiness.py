"""LANTRA >=200M-parameter readiness: parameter maths, token budget, corpus statistics,
deterministic duplicate-safe splits and eval-contamination checks. Read-only; never trains,
never touches checkpoints. Each figure is labelled measured / analytic / assumed."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .dedup import DedupStore, Fingerprinter
from .library import iter_files, logical_documents

CHINCHILLA_TOKENS_PER_PARAM = 20.0
ASSUMED_TOKENS_PER_WORD = 1.35  # English BPE; replaced by a measured ratio when the tokenizer loads


@dataclass(frozen=True)
class Arch:
    vocab: int = 50000
    d_model: int = 256
    ff: int = 1024
    enc_layers: int = 4
    dec_layers: int = 4
    tie_embeddings: bool = False
    tie_output: bool = False


CURRENT = Arch()
CANDIDATE_200M = Arch(d_model=1024, ff=4096, enc_layers=6, dec_layers=6, tie_embeddings=True, tie_output=True)


def parameter_count(a: Arch) -> dict:
    """Analytic count for a ``torch.nn.Transformer``-layout encoder-decoder (post-norm, biases)."""
    d, ff = a.d_model, a.ff
    enc_layer = 4 * d * d + 4 * d + 2 * d * ff + ff + d + 4 * d
    dec_layer = 8 * d * d + 8 * d + 2 * d * ff + ff + d + 6 * d
    emb = a.vocab * d * (1 if a.tie_embeddings else 2)
    out = 0 if a.tie_output else a.vocab * d + a.vocab
    parts = {"embeddings": emb, "encoder": a.enc_layers * enc_layer, "decoder": a.dec_layers * dec_layer, "output_projection": out}
    return {"parts": parts, "total": sum(parts.values()), "basis": "analytic (torch.nn.Transformer layout; verify with --exact on the real runtime)"}


def exact_count(a: Arch) -> Optional[int]:
    """Instantiate the repository's LanguageTransformer and count parameters (needs torch)."""
    try:
        from src.agents.language.modules.language_transformer import LanguageTransformer
        m = LanguageTransformer(src_vocab_size=a.vocab, tgt_vocab_size=a.vocab, d_model=a.d_model, nhead=max(1, a.d_model // 64),
                                num_encoder_layers=a.enc_layers, num_decoder_layers=a.dec_layers, dim_feedforward=a.ff,
                                tie_embeddings=a.tie_embeddings, tie_output_projection=a.tie_output)
        return sum(p.numel() for p in m.parameters())
    except Exception:  # noqa: BLE001
        return None


def tokens_per_word(sample_texts: Iterable[str]) -> tuple[float, str]:
    try:
        from src.agents.language.modules.language_tokenizer import LanguageTokenizer
        tok = LanguageTokenizer.load("data", "bpe_200d_50k") if False else LanguageTokenizer()
        words = toks = 0
        for t in sample_texts:
            ids = tok.encode(t)["input_ids"]
            toks += len(ids)
            words += len(t.split())
        if words:
            return toks / words, "measured with LanguageTokenizer on a sample"
    except Exception:  # noqa: BLE001
        pass
    return ASSUMED_TOKENS_PER_WORD, "ASSUMED (tokenizer not loadable here)"


def token_budget(params: int, unique_tokens: float, *, epochs_cap: float = 4.0) -> dict:
    target = params * CHINCHILLA_TOKENS_PER_PARAM
    return {"target_tokens_chinchilla": target, "unique_tokens_available": unique_tokens,
            "unique_fraction_of_target": unique_tokens / target if target else 0.0,
            "epochs_needed_on_unique_data": target / unique_tokens if unique_tokens else float("inf"),
            "within_repeat_cap": bool(unique_tokens) and target / unique_tokens <= epochs_cap,
            "additional_unique_tokens_for_cap": max(0.0, target / epochs_cap - unique_tokens),
            "basis": f"{CHINCHILLA_TOKENS_PER_PARAM:.0f} tokens/parameter (compute-optimal rule of thumb); repeated epochs beyond ~{epochs_cap:.0f} give diminishing returns"}


def split_of(group_key: str, seed: int = 1337, val: float = 0.01, test: float = 0.01) -> str:
    """Deterministic split of a *document group* key (exact-content hash, or the manifest digest of
    a split document), so duplicates and parts of one document can never straddle splits."""
    u = int.from_bytes(hashlib.sha256(f"{seed}|{group_key}".encode()).digest()[:8], "big") / 2 ** 64
    return "test" if u < test else "val" if u < test + val else "train"


def split_manifest(files: Iterable[Path], seed: int = 1337) -> dict:
    from src.training import lantra_corpus as lc
    out: dict[str, dict] = {}
    for p in files:
        fp = Fingerprinter(256)
        group = None
        try:
            for item in lc.extract_raw_documents(p):
                fp.feed(item.text)
                group = group or item.metadata.get("document_group")
        except Exception:  # noqa: BLE001
            continue
        key = group or fp.finish().exact
        if key:
            out[p.name] = {"group": key[:16], "split": split_of(key, seed)}
    return out


def contamination(store: DedupStore, eval_files: Iterable[Path]) -> list[dict]:
    """Eval documents that already appear (any dedup level) in the training library."""
    from src.training import lantra_corpus as lc
    hits = []
    for p in eval_files:
        fp = Fingerprinter(256)
        for item in lc.extract_raw_documents(p):
            fp.feed(item.text)
        v = store.check(fp.finish(), "eval")
        if v.duplicate and v.level != "source_identity":
            hits.append({"file": p.name, "level": v.level, "similarity": round(v.similarity, 3)})
    return hits


def build_report(store: DedupStore, lib: Path, bin_dir: Path, *, sample_texts: Iterable[str] = (), exact: bool = False) -> dict:
    stats = store.stats()
    words = sum(stats.get(k, {}).get("words", 0) for k in ("preexisting", "collected"))
    files = list(iter_files(lib, bin_dir))
    tpw, tpw_basis = tokens_per_word(sample_texts)
    unique_tokens = words * tpw
    archs = {}
    for name, a in (("current", CURRENT), ("candidate_200m", CANDIDATE_200M)):
        pc = parameter_count(a)
        archs[name] = {"config": a.__dict__, **pc, "exact_count": exact_count(a) if exact else None,
                       "token_budget": token_budget(pc["total"], unique_tokens)}
    return {
        "distinctions": {"parameters": "model size (analytic here)", "tokens": "tokenizer output length of unique text",
                         "bytes": "on-disk size", "unique_content": "documents/words surviving dedup",
                         "training_progress": "NOT measured here: no training was run and no checkpoint was read"},
        "corpus": {"files": len(files), "logical_documents": logical_documents(files),
                   "bytes": sum(p.stat().st_size for p in files), "dedup_indexed_documents": stats.get("documents", 0),
                   "unique_words_indexed": words, "preexisting": stats.get("preexisting", {}), "collected_by_v24": stats.get("collected", {}),
                   "tokens_per_word": tpw, "tokens_per_word_basis": tpw_basis, "estimated_unique_tokens": unique_tokens,
                   "indexed": "run `slai_scraper.py audit --index` first; unindexed files are not counted"},
        "architectures": archs,
        "checkpoint_compatibility": ("A 200M-class config changes d_model/ff/layers/tying, so existing ~46M checkpoints cannot be loaded into it; "
                                     "the tokenizer (50k BPE) and data format are unchanged, so the same corpus and vocabulary remain usable. "
                                     "No checkpoint was touched."),
        "splits": {"method": "sha256(seed|document-group) -> train/val/test (98/1/1); group = exact-content hash or the split-document digest",
                   "guarantee": "exact duplicates and parts of one split document always land in the same split"},
    }


def main_report(store_path: Path, lib: Path, bin_dir: Path, out: Optional[Path], exact: bool) -> dict:
    with DedupStore(store_path) as s:
        rep = build_report(s, lib, bin_dir, exact=exact)
    if out:
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
