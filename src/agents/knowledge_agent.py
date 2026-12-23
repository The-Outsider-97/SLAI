from __future__ import annotations

__version__ = "2.2.0"

"""
Knowledge Agent for SLAI (Scalable Learning Autonomous Intelligence).

Production-oriented knowledge retrieval and management agent with:
- TF-IDF retrieval from scratch
- Optional dense retrieval via SentenceTransformer
- Ontology expansion
- Governance-aware retrieval auditing
- Integrated knowledge memory, cache, sync, monitor, and action orchestration
"""

import hashlib
import json
import math
import yaml # type: ignore
import os
import re
import threading
import time
import numpy as np # type: ignore

from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Callable

from .base.utils.base_errors import BaseValidationError
from .base.utils.main_config_loader import load_global_config, get_config_section
from .base_agent import BaseAgent
from urllib.parse import urlsplit
from .governance.effect_boundary import guard_effect
from .runtime_contracts import RuntimeLifecycle
from .knowledge.utils.knowledge_errors import *
from .knowledge.utils.knowledge_helpers import *
from logs.logger import PrettyPrinter, get_logger # pyright: ignore[reportMissingImports]

logger = get_logger("Knowledge Agent")
printer = PrettyPrinter()

_TOKENIZER_INSTANCE = None


def cosine_sim(v1: Sequence[float], v2: Sequence[float]) -> float:
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


class KnowledgeAgent(BaseAgent):
    """Knowledge-centric retrieval and management agent."""

    _embedding_model_cache: Dict[str, Any] = {}
    _embedding_model_lock = threading.Lock()

    def __init__(self, shared_memory, agent_factory, config: Optional[dict] = None,
                 persist_file: Optional[str] = None, knowledge_memory: Optional[Any] = None,
                 knowledge_cache: Optional[Any] = None, perform_action: Optional[Any] = None,
                 ontology_manager: Optional[Any] = None, governor: Optional[Any] = None,
                 rule_engine: Optional[Any] = None, synchronizer: Optional[Any] = None,
                 monitor: Optional[Any] = None, orchestrator: Optional[Any] = None,
                 runtime_metrics: Optional[Any] = None ):
        super().__init__(shared_memory=shared_memory, agent_factory=agent_factory, config=config)
        self.shared_memory = shared_memory if shared_memory is not None else self.shared_memory
        self.agent_factory = agent_factory
        self.config = load_global_config()
        self.knowledge_config = get_config_section('knowledge_agent') or {}
        if config:
            self.knowledge_config.update(dict(config))

        self.source = self.knowledge_config.get("source", "knowledge_agent")
        self.tokenize = bool(self.knowledge_config.get("tokenize", True))
        self.is_query = bool(self.knowledge_config.get("is_query", True))
        self.stopwords_path = self.knowledge_config.get("stopwords")
        self.cache_size = self._coerce_positive_int(self.knowledge_config.get("cache_size"), 1000)
        self.retrieval_cache_ttl = self._coerce_positive_int(self.knowledge_config.get("ttl"), 600)
        self.first_pass = bool(self.knowledge_config.get("first_pass", True))
        self.max_workers = self._coerce_positive_int(self.knowledge_config.get("max_workers"), 4)
        self._decay_factor = self._coerce_float(self.knowledge_config.get("decay_factor"), 0.8)
        self.knowledge_tag = self.knowledge_config.get("knowledge_tag", "knowledge")
        self.retrieval_mode = str(self.knowledge_config.get("retrieval_mode", "tfidf")).lower()
        self.context_window = self._coerce_positive_int(self.knowledge_config.get("context_window"), 3)
        self.bias_threshold = self._coerce_float(self.knowledge_config.get("bias_threshold"), 0.7)
        self.directory_path = str(self.knowledge_config.get("directory_path", ""))
        self.embedding_model = self.knowledge_config.get("embedding_model")
        self.use_graph_ontology = bool(self.knowledge_config.get("use_graph_ontology", True))
        self.similarity_threshold = self._coerce_float(self.knowledge_config.get("similarity_threshold"), 0.3)
        self.bias_detection_enabled = bool(self.knowledge_config.get("bias_detection_enabled", False))
        self.use_ontology_expansion = bool(self.knowledge_config.get("use_ontology_expansion", True))

        configured_persist_file = self.knowledge_config.get("persist_file")
        self.persist_file = str(persist_file or configured_persist_file or "") or None
        self.cache_lock = threading.RLock()
        self._index_lock = threading.RLock()
        self._query_executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._token_cache_lock = threading.RLock()

        # Retain legacy/public attributes.
        self.knowledge_agent: List[Dict[str, Any]] = []
        self.cache = None
        self.learning_agent = None
        self.reasoning_agent = None

        self._owns_knowledge_memory = knowledge_memory is None
        self.knowledge_memory = (knowledge_memory if knowledge_memory is not None else self._create_knowledge_memory())
        if self.persist_file and hasattr(self.knowledge_memory, "persist_file"):
            self.knowledge_memory.persist_file = self.persist_file
        self.knowledge_cache = (knowledge_cache if knowledge_cache is not None else self._create_knowledge_cache())
        self.perform_action = (
            perform_action
            if perform_action is not None
            else self._create_perform_action(self.knowledge_memory)
        )
        self.ontology_manager = (
            ontology_manager if ontology_manager is not None else self._create_ontology_manager()
        )
        self.rule_engine = rule_engine if rule_engine is not None else self._create_rule_engine()
        self.governor = governor
        self._owns_governor = governor is None
        if self.governor is None:
            self.governor = self._initialize_governance()
        self._owns_synchronizer = synchronizer is None
        self.synchronizer = (
            synchronizer
            if synchronizer is not None
            else self._create_synchronizer(self.knowledge_memory, self.rule_engine)
        )
        self._owns_monitor = monitor is None
        self.monitor = (
            monitor
            if monitor is not None
            else self._create_monitor(self.knowledge_cache, self.rule_engine,
                                      self.governor, self.perform_action))
        self._owns_orchestrator = orchestrator is None
        self.orchestrator = (
            orchestrator
            if orchestrator is not None
            else self._create_orchestrator(
                self.knowledge_memory,
                self.knowledge_cache,
                self.rule_engine,
                self.governor,
                self.synchronizer,
                self.monitor,
                self.perform_action,
                manage_memory=self._owns_knowledge_memory,
                manage_synchronizer=self._owns_synchronizer,
                manage_monitor=self._owns_monitor,
            )
        )
        self.runtime_metrics = (runtime_metrics if runtime_metrics is not None else self._create_runtime_metrics())
        self.cache = self.knowledge_cache

        # Bind shared dependencies into components that can benefit from them.
        if hasattr(self.perform_action, "knowledge_memory"):
            self.perform_action.knowledge_memory = self.knowledge_memory
        if hasattr(self.monitor, "agent"):
            self.monitor.agent = self

        self.sbert_model = None
        self.doc_embeddings: Dict[str, np.ndarray] = {}
        self.doc_tf_idf_vectors: Dict[str, Dict[str, float]] = {}
        self.doc_tfidf_norms: Dict[str, float] = {}
        self._tfidf_postings: Dict[str, set[str]] = defaultdict(set)
        self.doc_vectors: Dict[str, np.ndarray] = {}
        self.doc_index: Dict[str, Dict[str, Any]] = {}
        self.embedding_fallback = None
        self.vocabulary: set[str] = set()
        self.document_frequency: Dict[str, int] = defaultdict(int)
        self.safety_check_callback = None
        self.total_documents = 0
        self.token_cache: Dict[str, List[str]] = {}
        self.sorted_vocab: List[str] = []
        self._vocab_dirty = False
        self.content_hashes: set[str] = set()
        #: Content hash per indexed doc_id, so a re-added source can be told from a duplicate.
        self.doc_content_hashes: Dict[str, str] = {}
        #: Bumped whenever the corpus or the sparse index changes, so cached answers expire.
        self._index_revision: int = 0
        self.expanded_terms_cache: Dict[str, str] = {}
        self.ontology = defaultdict(lambda: {"type": None, "relations": set()})
        self.stopwords = self._load_stopwords(self.stopwords_path)
        self._retrieval_history_key = f"context:{self.name}"

        if self.retrieval_mode in {"dense", "hybrid"}:
            self._initialize_sbert_model()

        logger.info(
            "Knowledge Agent initialized with retrieval_mode=%s max_workers=%s dense_model=%s",
            self.retrieval_mode,
            self.max_workers,
            self.embedding_model if self.sbert_model is not None else "disabled",
        )

    # ------------------------------------------------------------------
    # Configuration and initialization helpers
    # ------------------------------------------------------------------

    def _create_knowledge_memory(self):
        from .knowledge.knowledge_memory import KnowledgeMemory 

        return KnowledgeMemory()

    def _create_knowledge_cache(self):
        from .knowledge.knowledge_cache import KnowledgeCache

        return KnowledgeCache()

    def _create_perform_action(self, knowledge_memory):
        from .knowledge.perform_action import PerformAction

        return PerformAction(knowledge_memory=knowledge_memory)

    def _create_runtime_metrics(self):
        from .knowledge.runtime.metrics import RTMetrics

        return RTMetrics()

    def _create_ontology_manager(self):
        from .knowledge.ontology_manager import OntologyManager 

        return OntologyManager()

    def _create_rule_engine(self):
        from .knowledge.modules.rule_engine import RuleEngine 

        return RuleEngine()

    def _create_synchronizer(self, knowledge_memory, rule_engine):
        from .knowledge.knowledge_sync import KnowledgeSynchronizer

        return KnowledgeSynchronizer(knowledge_memory=knowledge_memory, rule_engine=rule_engine, autostart=False)

    def _create_monitor(self, knowledge_cache, rule_engine, governor, perform_action):
        from .knowledge.knowledge_monitor import KnowledgeMonitor

        return KnowledgeMonitor(
            agent=self,
            knowledge_cache=knowledge_cache,
            rule_engine=rule_engine,
            governor=governor,
            perform_action=perform_action,
            autostart=False,
        )

    def _create_orchestrator(
        self,
        knowledge_memory,
        knowledge_cache,
        rule_engine,
        governor,
        synchronizer,
        monitor,
        perform_action,
        *,
        manage_memory: bool,
        manage_synchronizer: bool,
        manage_monitor: bool,
    ):
        from .knowledge.knowledge_orchestrator import KnowledgeOrchestrator

        return KnowledgeOrchestrator(
            agent=self,
            memory=knowledge_memory,
            cache=knowledge_cache,
            rule_engine=rule_engine,
            governor=governor,
            synchronizer=synchronizer,
            monitor=monitor,
            action_executor=perform_action,
            create_governor=governor is not None,
            manage_memory=manage_memory,
            manage_synchronizer=manage_synchronizer,
            manage_monitor=manage_monitor,
            lazy_start=False,
        )

    def _coerce_positive_int(self, value: Any, default: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return max(parsed, 1)

    def _coerce_float(self, value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @property
    def decay_factor(self):
        return self._decay_factor

    @decay_factor.setter
    def decay_factor(self, value):
        self._decay_factor = self._coerce_float(value, 0.8)

    def _initialize_governance(self):
        if self.governor is not None:
            return self.governor
        governor_config = self.config.get("governor", {}) if isinstance(self.config, dict) else {}
        if not isinstance(governor_config, dict):
            governor_config = {}
        if governor_config.get("enabled", True):
            from .knowledge.governor import Governor

            governor = Governor(
                knowledge_agent=self,
                knowledge_memory=self.knowledge_memory,
                rule_engine=self.rule_engine,
            )
            logger.info("Governance subsystem initialized")
            return governor
        logger.info("Governance subsystem disabled")
        return None

    @classmethod
    def _get_or_create_embedding_model(cls, model_name: Optional[str]):
        if not model_name:
            return None
        with cls._embedding_model_lock:
            if model_name in cls._embedding_model_cache:
                return cls._embedding_model_cache[model_name]
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except Exception as import_error:
                logger.warning("SentenceTransformer import unavailable: %s", import_error)
                cls._embedding_model_cache[model_name] = None
                return None
            try:
                model = SentenceTransformer(
                    model_name,
                    device="cpu",
                    cache_folder="src/agents/knowledge/models/cache",
                )
            except Exception as exc:
                logger.warning("SBERT initialization failed for '%s': %s", model_name, exc)
                model = None
            cls._embedding_model_cache[model_name] = model
            return model

    def _initialize_sbert_model(self):
        self.sbert_model = self._get_or_create_embedding_model(self.embedding_model)
        if self.sbert_model is None and self.embedding_model:
            error = EmbeddingError(
                doc_id="<startup>",
                model_name=str(self.embedding_model),
                error_details="Unable to initialize dense embedding model",
            )
            error.report()

    def _load_stopwords(self, path: Optional[str]) -> set[str]:
        if not path:
            return set()
        resolved_path = Path(path)
        if not resolved_path.is_absolute():
            config_path = self.config.get("__config_path__") if isinstance(self.config, dict) else None
            candidates = [Path.cwd() / resolved_path]
            if config_path:
                config_dir = Path(config_path).resolve().parent
                candidates.extend([config_dir / resolved_path, config_dir.parent / resolved_path])
            resolved_path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        try:
            with open(resolved_path, "r", encoding="utf-8") as handle:
                if resolved_path.suffix.lower() in {".yaml", ".yml"}:
                    data = yaml.safe_load(handle) or {}
                else:
                    data = json.load(handle)
            if isinstance(data, dict):
                if "stopwords" in data and isinstance(data["stopwords"], dict):
                    iterable = data["stopwords"].get("items", [])
                elif "items" in data:
                    iterable = data.get("items", [])
                elif "Stopword" in data:
                    iterable = data.get("Stopword", [])
                elif "stopwords" in data and isinstance(data["stopwords"], list):
                    iterable = data.get("stopwords", [])
                else:
                    iterable = data.keys()
            elif isinstance(data, list):
                iterable = data
            else:
                iterable = []
            return {str(token).strip().lower() for token in iterable if str(token).strip()}
        except Exception as exc:
            logger.warning("Failed to load stopwords from %s: %s", resolved_path, exc)
            return set()

    # ------------------------------------------------------------------
    # Document ingestion and indexing
    # ------------------------------------------------------------------
    def load_from_directory(self):
        """Load .txt and .json files from the configured directory."""
        if not self.directory_path:
            logger.warning("Knowledge directory path is not configured")
            return 0
        if not os.path.isdir(self.directory_path):
            logger.error("Invalid knowledge directory: %s", self.directory_path)
            return 0

        initial_count = len(self.knowledge_agent)
        for filename in os.listdir(self.directory_path):
            file_path = os.path.join(self.directory_path, filename)
            try:
                if filename.endswith(".txt"):
                    with open(file_path, "r", encoding="utf-8") as handle:
                        text = handle.read().strip()
                    self.add_document(
                        text,
                        metadata={
                            "source": filename,
                            "timestamp": time.time(),
                            "path": file_path,
                        },
                    )
                elif filename.endswith(".json"):
                    with open(file_path, "r", encoding="utf-8") as handle:
                        data = json.load(handle)
                    if isinstance(data, dict):
                        entries = data.get("documents") or data.get("items") or [data]
                    elif isinstance(data, list):
                        entries = data
                    else:
                        logger.warning("Skipping unsupported JSON structure in %s", filename)
                        continue
                    for entry in entries:
                        if isinstance(entry, dict):
                            text = entry.get("text") or entry.get("content") or json.dumps(entry, ensure_ascii=False)
                            metadata = dict(entry.get("metadata", {})) if isinstance(entry.get("metadata"), dict) else {}
                            metadata.setdefault("source", filename)
                            metadata.setdefault("path", file_path)
                        elif isinstance(entry, str):
                            text = entry
                            metadata = {"source": filename, "path": file_path}
                        else:
                            logger.warning("Skipping malformed entry in %s: %r", filename, entry)
                            continue
                        self.add_document(text, metadata=metadata)
            except Exception as exc:
                logger.error("Failed to load %s: %s", filename, exc, exc_info=True)

        return len(self.knowledge_agent) - initial_count

    def add_document(self, text, doc_id=None, metadata=None):
        """Store documents, generate TF-IDF, and optionally dense embeddings."""
        try:
            if isinstance(text, tuple) and len(text) == 3:
                raise PermissionError(
                    "Unscoped ontology writes are disabled on the public legacy index; "
                    "use the authorization-aware canonical knowledge service"
                )

            if not isinstance(text, str) or len(text.strip()) < 3:
                raise InvalidDocumentError(text, "Document text must be a non-empty string of length >= 3")

            normalized_text = text.strip()
            content_hash = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
            with self._index_lock:
                assigned_doc_id = str(doc_id or content_hash)
                existing = self.doc_index.get(assigned_doc_id)
                if content_hash in self.content_hashes:
                    if existing is not None and self.doc_content_hashes.get(assigned_doc_id) == content_hash:
                        logger.debug("Document %s is unchanged; nothing to index", assigned_doc_id)
                        return {"doc_id": assigned_doc_id, "status": "unchanged"}
                    logger.debug("Document content already indexed under another id; skipping duplicate")
                    return {"doc_id": assigned_doc_id, "status": "duplicate_content"}

                tokens = self._preprocess(normalized_text)
                doc_metadata = dict(metadata or {})
                if doc_metadata.get("visibility") != "public":
                    raise PermissionError(
                        "Legacy document index accepts only explicitly classified public data; "
                        "use assurance.KnowledgeRepository for project/organization knowledge"
                    )
                doc_metadata.setdefault("timestamp", time.time())
                doc_metadata.setdefault("source", self.source)
                if self.bias_detection_enabled and self.governor is not None:
                    doc_metadata["bias"] = self._detect_bias_metadata(normalized_text)

                document = {
                    "doc_id": assigned_doc_id,
                    "text": normalized_text,
                    "tokens": tokens,
                    "metadata": doc_metadata,
                }

                if existing is not None:
                    # A changed source under a known id is a new version. Keeping the old text
                    # silently left retrieval serving the superseded version for ever.
                    self._retire_document_locked(assigned_doc_id)
                status = "indexed" if existing is None else "superseded"
                self.content_hashes.add(content_hash)
                self.doc_content_hashes[assigned_doc_id] = content_hash
                self.knowledge_agent.append(document)
                self.doc_index[assigned_doc_id] = document
                self.total_documents += 1
                self._update_vocabulary(tokens)
                self._index_revision += 1
                tfidf_vector = self._calculate_tfidf(tokens)
                self.doc_tf_idf_vectors[assigned_doc_id] = tfidf_vector
                self.doc_tfidf_norms[assigned_doc_id] = math.sqrt(sum(float(value) * float(value) for value in tfidf_vector.values()))
                for term in tfidf_vector:
                    self._tfidf_postings[term].add(assigned_doc_id)

            self._maybe_compute_dense_embedding(assigned_doc_id, normalized_text)
            return {"doc_id": assigned_doc_id, "status": status}
        except InvalidDocumentError as exc:
            exc.report()
            logger.warning(str(exc))
        except (OntologyError, PermissionError):
            raise  # a refusal is not a technical failure, and trying again would not help
        except Exception as exc:
            error = MemoryUpdateError(
                key=str(doc_id or "<generated>"),
                value=text,
                error_details=str(exc),
            )
            error.report()
            logger.error("Document add failed: %s", exc, exc_info=True)
            raise error from exc

    def _retire_document_locked(self, doc_id: str) -> None:
        """Remove one document's contribution to the sparse index. Call with ``_index_lock`` held."""
        document = self.doc_index.pop(doc_id, None)
        if document is None:
            return
        try:
            self.knowledge_agent.remove(document)
        except ValueError:
            self.knowledge_agent[:] = [item for item in self.knowledge_agent if item.get("doc_id") != doc_id]
        self.total_documents = max(0, self.total_documents - 1)
        old_hash = self.doc_content_hashes.pop(doc_id, None)
        if old_hash is not None:
            self.content_hashes.discard(old_hash)
        for token in set(document.get("tokens", ()) or ()):
            remaining = self.document_frequency.get(token, 0) - 1
            if remaining > 0:
                self.document_frequency[token] = remaining
            else:
                self.document_frequency.pop(token, None)
                self.vocabulary.discard(token)
        for term in list(self.doc_tf_idf_vectors.pop(doc_id, {}) or {}):
            postings = self._tfidf_postings.get(term)
            if postings is not None:
                postings.discard(doc_id)
                if not postings:
                    self._tfidf_postings.pop(term, None)
        self.doc_tfidf_norms.pop(doc_id, None)
        self.doc_vectors.pop(doc_id, None)
        self._vocab_dirty = True
        self._index_revision += 1

    def _update_vocabulary(self, tokens: Sequence[str]) -> None:
        unique_tokens = set(tokens)
        for token in unique_tokens:
            self.document_frequency[token] += 1

        self.vocabulary.update(unique_tokens)
        self._vocab_dirty = True

    def _maybe_compute_dense_embedding(self, doc_id: str, text: str) -> None:
        if self.retrieval_mode not in {"dense", "hybrid"}:
            return
        if self.sbert_model is None:
            self._initialize_sbert_model()
        if self.sbert_model is None:
            return
        try:
            embedding = np.asarray(self.sbert_model.encode(text, show_progress_bar=False), dtype=np.float32)
            with self._index_lock:
                self.doc_embeddings[doc_id] = embedding
        except Exception as exc:
            error = EmbeddingError(doc_id=doc_id, model_name=str(self.embedding_model), error_details=str(exc))
            error.report()
            logger.warning("Dense embedding generation failed for %s: %s", doc_id, exc)


    def retrieve_documents_by_type(self, doc_type: str) -> List[Dict[str, Any]]:
        documents = []
        for doc in self.knowledge_agent:
            if doc.get("metadata", {}).get("type") == doc_type:
                text = doc.get("text")
                if isinstance(text, str):
                    try:
                        documents.append(json.loads(text))
                    except json.JSONDecodeError:
                        documents.append({"text": text, "metadata": doc.get("metadata", {})})
        return documents

    def attach_reasoning(self, reasoning_agent):
        self.reasoning_agent = reasoning_agent
        logger.info("Reasoning agent attached to KnowledgeAgent")

    def attach_learning(self, learning_agent):
        self.learning_agent = learning_agent
        logger.info("Learning agent attached to KnowledgeAgent")

    def add_to_ontology(self, subject: str, predicate: str, obj: str):
        self.ontology[subject]["relations"].add((predicate, obj))
        if predicate in ("is_a", "type", "class"):
            self.ontology[subject]["type"] = obj

    # ------------------------------------------------------------------
    # Retrieval and query expansion
    # ------------------------------------------------------------------
    def fetch_web_content(self, url: str) -> str:
        try:
            import requests  # type: ignore

            guard_effect("network_outbound", urlsplit(url).netloc or "http")

            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response.text
        except Exception as exc:
            error = RetrievalError(query=url, reason=str(exc), retrieval_mode="http")
            error.report()
            logger.error("Web retrieval failed: %s", exc)
            return ""

    def precompute_expansions(self, terms: set, max_terms=5000):
        significant_terms = sorted({str(term) for term in terms if str(term).strip()}, key=len, reverse=True)[:max_terms]
        with ThreadPoolExecutor(max_workers=min(8, self.max_workers)) as executor:
            futures = {executor.submit(self._compute_expansion, term): term for term in significant_terms}
            for future in as_completed(futures):
                term = futures[future]
                try:
                    self.expanded_terms_cache[term] = future.result()
                except Exception as exc:
                    logger.error("Expansion failed for %s: %s", term, exc)

    def _compute_expansion(self, term: str) -> str:
        expanded = set([term])
        visited = set()
        queue = deque([term])
        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            if current in self.ontology:
                node = self.ontology[current]
                if node.get("type"):
                    queue.append(node["type"])
                    expanded.add(node["type"])
                for predicate, obj in node.get("relations", set()):
                    expanded.update([predicate, obj])
                    queue.append(obj)
            if self.use_ontology_expansion:
                try:
                    for related in self.ontology_manager.expand_query([current]):
                        if related not in visited:
                            expanded.add(related)
                            queue.append(related)
                except Exception as exc:
                    error = OntologyError("expand_query", current, str(exc))
                    error.report()
                    logger.warning("Ontology expansion failed for %s: %s", current, exc)
        return " ".join(sorted(expanded))

    def get_expansion(self, term: str) -> str:
        cached = self.expanded_terms_cache.get(term)
        if cached is not None:
            return cached
        expansion = self._compute_expansion(term)
        self.expanded_terms_cache[term] = expansion
        return expansion

    def _expand_with_ontology(self, terms: Sequence[str]) -> str:
        expanded = set()
        for term in terms:
            expanded.add(term)
            expanded.update(self.get_expansion(term).split())
            try:
                expanded.update(self.ontology_manager.get_types(term))
            except Exception as exc:
                error = OntologyError("get_types", term, str(exc))
                error.report()
                logger.warning("Ontology type lookup failed for %s: %s", term, exc)
        return " ".join(sorted(expanded))

    def predict(self, state: Any = None) -> Dict[str, Any]:
        """Answer a text query, given directly or as ``{"query": ...}`` (``text`` is accepted too), with its best match."""
        query = state
        if isinstance(state, Mapping):
            query = state.get("query", state.get("text"))
        if not isinstance(query, str) or not query.strip():
            raise BaseValidationError("KnowledgeAgent needs a non-empty text query.", component=self.name, operation="predict",
                                      details={"received": type(query).__name__})
        results = self.retrieve(query, k=1)
        if not results:
            return {"status": "no_match", "top_result": "No results found", "confidence_score": 0.0, "document_id": None}
        score, doc = results[0]
        return {
            "status": "success",
            "top_result": doc.get("text", ""),
            "confidence_score": float(score),
            "document_id": doc.get("doc_id"),
        }

    def _record_retrieval_metrics(self, start_time: float, *, cache_hit: bool) -> None:
        latency = max(0.0, time.time() - start_time)
        self.performance_metrics["cache_hits"].append(1 if cache_hit else 0)
        self.performance_metrics["retrieval_times"].append(latency)

        def emit_runtime_metrics() -> None:
            if hasattr(self.runtime_metrics, "inc_counter"):
                counter = (
                    "knowledge_cache_hits_total"
                    if cache_hit
                    else "knowledge_cache_misses_total"
                )
                self.runtime_metrics.inc_counter(counter)
            if hasattr(self.runtime_metrics, "observe_histogram"):
                self.runtime_metrics.observe_histogram(
                    "knowledge_retrieval_latency_seconds",
                    latency,
                )
            if hasattr(self.runtime_metrics, "set_gauge"):
                self.runtime_metrics.set_gauge(
                    "knowledge_cache_size",
                    float(len(self.knowledge_cache)),
                )
                if hasattr(self.knowledge_memory, "get_statistics"):
                    statistics = self.knowledge_memory.get_statistics()
                    self.runtime_metrics.set_gauge(
                        "knowledge_memory_size",
                        float(statistics.get("active_entries", 0)),
                    )

        self._run_optional_runtime_operation(
            "telemetry",
            "knowledge.retrieval_metrics",
            emit_runtime_metrics,
        )

    def retrieve(self, query, k=5):
        query = "" if query is None else str(query)
        if not query.strip():
            return []

        start_time = time.time()
        cache_key = hashlib.sha256(
            # The document count alone did not change when a document was replaced, so a cached
            # answer kept being served for the superseded text.
            f"public-only:{self.retrieval_mode}:{k}:{len(self.knowledge_agent)}:"
            f"{self._index_revision}:{query}".encode("utf-8")
        ).hexdigest()
        with self.cache_lock:
            cached_result = self.knowledge_cache.get(cache_key)
        if cached_result is not None:
            self._record_retrieval_metrics(start_time, cache_hit=True)
            return [(score, doc) for score, doc in cached_result
                    if doc.get("metadata", {}).get("visibility") == "public"]

        if query.strip() == "*":
            results = [(1.0, doc) for doc in self.knowledge_agent
                       if doc.get("metadata", {}).get("visibility") == "public"][:k]
            with self.cache_lock:
                self.knowledge_cache.set(cache_key, results, ttl=self.retrieval_cache_ttl)
            self._record_retrieval_metrics(start_time, cache_hit=False)
            return results

        if not self.knowledge_agent:
            self._record_retrieval_metrics(start_time, cache_hit=False)
            return []

        original_tokens = self._preprocess(query)
        if not original_tokens:
            self._record_retrieval_metrics(start_time, cache_hit=False)
            return []

        expanded_query = query
        if self.use_ontology_expansion and self.first_pass:
            expanded_query = self._expand_with_ontology(original_tokens)

        tfidf_results = self._retrieve_tfidf(expanded_query)
        dense_results = self._retrieve_dense(expanded_query)
        combined = self._combine_results(tfidf_results, dense_results)
        final_results = [(score, doc) for score, doc in combined
                         if doc.get("metadata", {}).get("visibility") == "public"][:k]

        if self.governor is not None:
            try:
                self.governor.audit_retrieval(
                    query=query,
                    results=final_results,
                    context={
                        "timestamp": time.time(),
                        "user": self._safe_shared_get("current_user"),
                        "module": "knowledge_retrieval",
                        "retrieval_mode": self.retrieval_mode,
                        "expanded_query_used": expanded_query != query,
                    },
                )
            except Exception as exc:
                violation = GovernanceViolation(
                    policy_name="retrieval_audit_failure",
                    violation_details={"error": str(exc)},
                    query=query,
                )
                violation.report()
                logger.warning("Retrieval audit failed: %s", exc)

        if self.bias_detection_enabled:
            try:
                final_results = self._apply_bias_analysis(final_results)
            except Exception as exc:
                error = BiasDetectionError(text_sample=query, error_details=str(exc))
                error.report()
                logger.warning("Bias analysis failed: %s", exc)

        serializable_results = [(float(score), doc) for score, doc in final_results]
        with self.cache_lock:
            self.knowledge_cache.set(
                cache_key,
                serializable_results,
                ttl=self.retrieval_cache_ttl,
            )

        self._safe_shared_set(
            "knowledge:last_retrieval",
            {
                "query": query,
                "retrieval_mode": self.retrieval_mode,
                "timestamp": time.time(),
                "results": [
                    {
                        "score": float(score),
                        "doc_id": doc.get("doc_id"),
                        "text": doc.get("text"),
                        "metadata": doc.get("metadata", {}),
                    }
                    for score, doc in serializable_results
                ],
            },
        )
        self._safe_shared_set(
            "retrieved_knowledge",
            [doc.get("text", "") for _, doc in serializable_results],
        )
        self._safe_shared_increment(f"knowledge:metrics:{self.name}:retrieval_count", 1)
        self._record_retrieval_metrics(start_time, cache_hit=False)
        return serializable_results

    def _retrieve_tfidf(self, query_text: str) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Retrieve with exact sparse TF-IDF cosine similarity.

        This produces the same mathematical cosine score as dense vocabulary
        vectors without materializing O(|vocabulary|) arrays for each document.
        """

        query_tokens = self._preprocess(query_text)
        if not query_tokens:
            return []

        query_vector = self._calculate_tfidf(query_tokens)
        if not query_vector:
            return []

        query_norm = math.sqrt(
            sum(
                float(value) * float(value)
                for value in query_vector.values()
            )
        )

        if query_norm <= 0.0:
            return []

        # A TF-IDF cosine score can only be non-zero when at least one term
        # is shared. Use the inverted index to eliminate impossible matches.
        candidate_ids: set[str] = set()
        for term in query_vector:
            candidate_ids.update(self._tfidf_postings.get(term, ()))

        if not candidate_ids:
            return []
        results: List[Tuple[float, Dict[str, Any]]] = []

        # Iterate knowledge_agent rather than the set to retain deterministic
        # document ordering for equal scores.
        for doc in self.knowledge_agent:
            doc_id = str(doc.get("doc_id", ""))
            if doc_id not in candidate_ids:
                continue

            doc_vector = self.doc_tf_idf_vectors.get(doc_id)
            if not doc_vector:
                continue

            doc_norm = self.doc_tfidf_norms.get(doc_id, 0.0)
            if doc_norm <= 0.0:
                continue

            # Iterate the smaller sparse mapping.
            if len(query_vector) <= len(doc_vector):
                dot_product = sum(float(query_value) * float(doc_vector.get(term, 0.0))
                    for term, query_value
                    in query_vector.items()
                )
            else:
                dot_product = sum(float(doc_value) * float(query_vector.get(term, 0.0))
                    for term, doc_value
                    in doc_vector.items()
                )

            if dot_product <= 0.0:
                continue

            similarity = (
                dot_product
                / (query_norm * doc_norm)
            )

            if similarity >= self.similarity_threshold:
                results.append((float(similarity), doc))

        results.sort(key=lambda item: item[0], reverse=True)

        return results

    def _retrieve_dense(self, query_text: str) -> List[Tuple[float, Dict[str, Any]]]:
        if self.retrieval_mode not in {"dense", "hybrid"}:
            return []
        if self.sbert_model is None:
            self._initialize_sbert_model()
        if self.sbert_model is None or not self.doc_embeddings:
            return []
        try:

            query_embedding = np.asarray(self.sbert_model.encode(query_text, show_progress_bar=False), dtype=np.float32).reshape(-1)
            query_norm = float(np.linalg.norm(query_embedding))
            if query_norm <= 0.0:
                return []

            results = []

            for doc_id, doc_embedding in self.doc_embeddings.items():
                doc = self.doc_index.get(doc_id)
                if doc is None:
                    continue

                vector = np.asarray(doc_embedding, dtype=np.float32).reshape(-1)
                doc_norm = float(np.linalg.norm(vector))
                if doc_norm <= 0.0:
                    continue

                similarity = float(
                    np.dot(query_embedding, vector)
                    / (query_norm * doc_norm)
                )

                if similarity >= self.similarity_threshold:
                    results.append((similarity, doc))

            return sorted(results, key=lambda item: item[0], reverse=True)

        except Exception as exc:
            error = EmbeddingError(doc_id="<query>", model_name=str(self.embedding_model), error_details=str(exc))
            error.report()
            logger.warning("Dense query encoding failed: %s", exc)
            return []

    def _combine_results(
        self,
        tfidf_results: List[Tuple[float, Dict[str, Any]]],
        dense_results: List[Tuple[float, Dict[str, Any]]],
    ) -> List[Tuple[float, Dict[str, Any]]]:
        if self.retrieval_mode == "tfidf":
            return tfidf_results
        if self.retrieval_mode == "dense":
            return dense_results

        dense_weight = 0.7
        tfidf_weight = 0.3
        merged: Dict[str, Dict[str, Any]] = {}
        for score, doc in dense_results:
            merged.setdefault(doc["doc_id"], {"score": 0.0, "doc": doc})["score"] += score * dense_weight
        for score, doc in tfidf_results:
            merged.setdefault(doc["doc_id"], {"score": 0.0, "doc": doc})["score"] += score * tfidf_weight

        if self.retrieval_mode == "hybrid" and not merged:
            return tfidf_results or dense_results

        return sorted(
            [(payload["score"], payload["doc"]) for payload in merged.values()],
            key=lambda item: item[0],
            reverse=True,
        )

    def retrieve_batch(self, original_texts: List[str], k: int = 2) -> List[List[Tuple[float, Dict[str, Any]]]]:
        if not original_texts:
            return []
        if not self.knowledge_agent:
            return [[] for _ in original_texts]

        results: List[List[Tuple[float, Dict[str, Any]]]] = [[] for _ in original_texts]
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {
                executor.submit(self.retrieve, query, k): idx
                for idx, query in enumerate(original_texts)
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    error = RetrievalError(
                        query=str(original_texts[idx]),
                        reason=str(exc),
                        retrieval_mode="batch",
                    )
                    error.report()
                    logger.error("Batch retrieval failed for index %s: %s", idx, exc)
                    results[idx] = []
        return results

    def _dict_to_numpy(self, vector: Dict[str, float]) -> np.ndarray:
        """
        Legacy dense conversion helper.

        Retrieval itself must remain sparse. This method is retained only for
        callers that explicitly require a dense vocabulary-aligned vector.
        """
        if self._vocab_dirty or not self.sorted_vocab:
            self.sorted_vocab = sorted(self.vocabulary)
            self._vocab_dirty = False

        return np.fromiter(
            (
                float(vector.get(term, 0.0))
                for term in self.sorted_vocab
            ),
            dtype=np.float32,
            count=len(self.sorted_vocab),
        )

    def _preprocess(self, text: str) -> List[str]:
        normalized_text = str(text or "").strip().lower()
        if not normalized_text:
            return []
        with self._token_cache_lock:
            cached = self.token_cache.get(normalized_text)
            if cached is not None:
                return list(cached)
        cleaned_text = re.sub(r"[^\w\s]", " ", normalized_text)
        tokens = [token for token in cleaned_text.split() if token and token not in self.stopwords]
        with self._token_cache_lock:
            self.token_cache[normalized_text] = list(tokens)
        return tokens

    def _calculate_tfidf(self, tokens: List[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        total_terms = float(len(tokens))
        vector: Dict[str, float] = {}
        for token, count in counts.items():
            term_tf = count / total_terms
            idf = math.log((self.total_documents + 1) / (self.document_frequency.get(token, 0) + 1)) + 1
            vector[token] = term_tf * idf
        return vector

    def _cosine_similarity(self, vec_a, vec_b):
        all_terms = sorted(set(vec_a.keys()) | set(vec_b.keys()))
        if not all_terms:
            return 0.0
        a = [vec_a.get(term, 0.0) for term in all_terms]
        b = [vec_b.get(term, 0.0) for term in all_terms]
        return cosine_sim(a, b)

    # ------------------------------------------------------------------
    # Knowledge memory integration
    # ------------------------------------------------------------------
    def update_memory(self, key: str, value: Any, metadata: Optional[dict] = None, context: Optional[dict] = None, ttl: Optional[int] = None ):
        try:
            self.knowledge_memory.update(key=key, value=value, metadata=metadata, context=context, ttl=ttl)
            recalled = self.knowledge_memory.recall(key=key)
            _, stored_metadata = recalled[0] if recalled else (None, {})
            return {
                "key": key,
                "value": value,
                "context": context,
                "metadata": stored_metadata,
                "relevance": stored_metadata.get("relevance", 1.0),
                "ttl": ttl,
            }
        except Exception as exc:
            error = MemoryUpdateError(key=key, value=value, error_details=str(exc))
            error.report()
            logger.error("Memory update failed: %s", exc, exc_info=True)
            raise error from exc

    def recall_memory(self, key: Optional[str] = None, filters: Optional[dict] = None, sort_by: Optional[str] = None, top_k: Optional[int] = None) -> list:
        return self.knowledge_memory.recall(key=key, filters=filters, sort_by=sort_by, top_k=top_k)

    def _apply_filters(self, metadata: dict, filters: dict) -> bool:
        return all(metadata.get(k) == v for k, v in (filters or {}).items())

    # ------------------------------------------------------------------
    # Higher-level behaviors
    # ------------------------------------------------------------------
    def _detect_bias_metadata(self, text: str) -> dict:
        if self.governor is None:
            return {"detected": False, "confidence": 0.0, "categories": {}}
        try:
            confidence = float(self.governor._detect_unethical_content(text))
            categories = dict(self.governor._detect_bias(text))
            return {
                "detected": confidence > self.bias_threshold,
                "confidence": confidence,
                "categories": categories,
            }
        except Exception as exc:
            error = BiasDetectionError(text_sample=text, error_details=str(exc))
            error.report()
            logger.warning("Bias metadata detection failed: %s", exc)
            return {"detected": False, "confidence": 0.0, "categories": {}}

    def _apply_bias_analysis(self, results: list) -> list:
        analyzed_results = []
        for score, doc in results:
            bias_meta = doc.get("metadata", {}).get("bias", {})
            doc_copy = dict(doc)
            doc_copy["bias_summary"] = {
                "is_biased": bias_meta.get("detected", False),
                "confidence": bias_meta.get("confidence", 0.0),
                "dominant_category": max(
                    bias_meta.get("categories", {}).items(),
                    key=lambda item: item[1],
                    default=("none", 0),
                )[0],
            }
            analyzed_results.append((score, doc_copy))
        return analyzed_results

    def contextual_search(self, query):
        context = self._safe_shared_get(self._retrieval_history_key)
        if not isinstance(context, deque):
            context = deque(maxlen=self.context_window)

        current_tokens = self._preprocess(query)
        current_terms = self._extract_significant_terms(current_tokens, top_n=10)
        context.append({"timestamp": time.time(), "terms": current_terms, "raw_query": query})
        self._safe_shared_set(self._retrieval_history_key, context)

        augmented_terms = []
        for idx, entry in enumerate(reversed(context)):
            weight = self.decay_factor ** idx
            augmented_terms.extend([term for term in entry["terms"] for _ in range(max(int(weight * 10), 1))])
        augmented_terms.extend(current_terms * 10)
        if self.bias_detection_enabled:
            augmented_terms.extend(["unbiased", "factual"])
        return self.retrieve(" ".join(augmented_terms))

    def _extract_significant_terms(self, tokens, top_n=5):
        tfidf = self._calculate_tfidf(tokens)
        sorted_terms = sorted(tfidf.items(), key=lambda item: item[1], reverse=True)
        return [term for term, _ in sorted_terms[:top_n]]

    def get_references_for_concepts(self, concepts: list, k: int = 3) -> list:
        references = []
        for concept in concepts:
            if not isinstance(concept, str) or not concept.strip():
                continue
            for _, doc in self.retrieve(concept, k=k):
                references.append(doc.get("text", ""))
        return references

    def broadcast_knowledge(self, context=None, ttl: int = 300):
        broadcast_keys = []
        public_documents = [doc for doc in self.knowledge_agent
                            if doc.get("metadata", {}).get("visibility") == "public"]
        for idx, doc in enumerate(public_documents[-5:]):
            key = f"{self.knowledge_tag}:{idx}"
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            enriched = {
                "value": text,
                "metadata": {
                    "timestamp": time.time(),
                    "tags": self.knowledge_tag if isinstance(self.knowledge_tag, list) else [self.knowledge_tag],
                    "source": self.source,
                    "context": context,
                    **metadata,
                },
            }
            self._safe_shared_set(key, enriched, ttl=ttl)
            self._safe_shared_publish(
                "broadcast_channel",
                {"key": key, "value": text, "metadata": enriched["metadata"]},
            )
            broadcast_keys.append(key)
        return broadcast_keys

    def discover_rules(self) -> list:
        if self.governor is not None:
            try:
                raw_rules = self.governor.get_approved_rules()
                return self._process_rules(raw_rules)
            except Exception as exc:
                logger.warning("Governor rule discovery failed: %s", exc)
        try:
            if hasattr(self.rule_engine, "get_rules_by_category"):
                rules = self.rule_engine.get_rules_by_category("governance_approved")
            else:
                rules = []
            return self._process_rules(rules)
        except Exception as exc:
            logger.error("Rule discovery failed: %s", exc)
            return []

    def _process_rules(self, raw_rules: list) -> list:
        min_confidence = 0.7
        processed_rules = []
        for rule in raw_rules:
            if not isinstance(rule, dict):
                continue
            if float(rule.get("confidence", 1.0)) < min_confidence:
                continue
            rule_copy = dict(rule)
            rule_id = rule_copy.get("id")
            if rule_id:
                try:
                    matches = self.recall_memory(filters={"type": "system_rule", "id": rule_id})
                    if matches:
                        _, metadata = matches[0]
                        rule_copy["metadata"] = metadata
                except Exception as exc:
                    logger.warning("Failed to annotate rule %s: %s", rule_id, exc)
            processed_rules.append(rule_copy)
        return processed_rules

    def respond_to_query(self, query):
        context = {
            "user": self._safe_shared_get("current_user"),
            "module": "query_processing",
            "timestamp": time.time(),
        }
        retrieved = self.retrieve(query)
        if not retrieved:
            return {"response": "No relevant information found", "confidence": 0.0}

        audit_report = {"violations": []}
        if self.governor is not None:
            try:
                audit_report = self.governor.audit_retrieval(query=query, results=retrieved, context=context)
                violations = audit_report.get("violations", [])
                critical_threshold = getattr(self.governor.violation_thresholds, "critical", 0.8)
                if any(v.get("score", 0.0) > critical_threshold for v in violations):
                    return {
                        "response": "Response blocked due to policy violations",
                        "violations": violations,
                    }
            except Exception as exc:
                violation = GovernanceViolation(
                    policy_name="query_response_audit_failure",
                    violation_details={"error": str(exc)},
                    query=query,
                )
                violation.report()

        bias_analysis = []
        if self.bias_detection_enabled:
            for _, doc in retrieved:
                bias_meta = doc.get("metadata", {}).get("bias", {})
                if bias_meta.get("detected"):
                    bias_analysis.append(
                        {
                            "source": doc.get("metadata", {}).get("source"),
                            "categories": bias_meta.get("categories", {}),
                        }
                    )

        current_time = time.time()
        freshness_threshold_seconds = 720 * 3600
        if self.governor is not None:
            freshness_threshold_seconds = int(self.governor.freshness_threshold) * 3600
        fresh_results = []
        for score, doc in retrieved:
            doc_time = doc.get("metadata", {}).get("timestamp", 0) or 0
            if current_time - float(doc_time) < freshness_threshold_seconds:
                fresh_results.append((score, doc))
        # Falling back to expired sources is allowed, but the answer has to say so: without this
        # a reply built only from stale documents looked exactly like a fresh one.
        served_stale = not fresh_results and bool(retrieved)
        final_results = fresh_results if fresh_results else retrieved
        stale_sources = [
            doc.get("metadata", {}).get("source", "unknown")
            for _, doc in final_results
            if current_time - float(doc.get("metadata", {}).get("timestamp", 0) or 0) >= freshness_threshold_seconds
        ]

        response_text = "\n\n".join(doc.get("text", "") for _, doc in final_results[:3])
        return {
            "response": response_text,
            "confidence": float(final_results[0][0]) if final_results else 0.0,
            "sources": [doc.get("metadata", {}).get("source", "unknown") for _, doc in final_results],
            "bias_analysis": bias_analysis,
            "violations": audit_report.get("violations", []),
            "freshness": {
                "threshold_hours": freshness_threshold_seconds / 3600.0,
                "fresh_sources": len(final_results) - len(stale_sources),
                "stale_sources": stale_sources,
                "answered_from_stale_sources_only": served_stale,
            },
        }

    def _detect_action_trigger(self, query, results):
        action_triggers = {
            "update",
            "modify",
            "create",
            "delete",
            "execute",
            "perform",
            "run",
            "notify",
            "alert",
            "change",
        }
        query_lower = str(query or "").lower()
        if any(trigger in query_lower for trigger in action_triggers):
            return "user_requested_action"

        for _, doc in results:
            content = doc.get("text", "").lower()
            if "required action:" in content or "next steps:" in content:
                return "content_suggested_action"

        if self.governor is not None and getattr(self.governor, "rule_engine", None) is not None:
            try:
                inferences = self.governor.rule_engine.apply(
                    {
                        "query": query,
                        "results": [doc.get("text", "") for _, doc in results],
                    }
                )
                if isinstance(inferences, dict) and inferences.get("action_required"):
                    return inferences["action_required"]
            except Exception as exc:
                logger.warning("Action inference failed: %s", exc)
        return None

    def _calculate_relevance(self, value: Any, context: Optional[dict]) -> float:
        if not context:
            return 0.5
        value_text = str(value)
        context_query = context.get("query", "") or context.get("source", "")
        if not value_text.strip() or not str(context_query).strip():
            return 0.25

        score = self._fallback_relevance_tfidf(value_text, str(context_query))
        if self.retrieval_mode in {"dense", "hybrid"}:
            if self.sbert_model is None:
                self._initialize_sbert_model()
            if self.sbert_model is not None:
                try:
                    emb_value = self.sbert_model.encode(value_text, show_progress_bar=False)
                    emb_context = self.sbert_model.encode(str(context_query), show_progress_bar=False)
                    val_list = emb_value.tolist() if hasattr(emb_value, 'tolist') else list(emb_value)
                    ctx_list = emb_context.tolist() if hasattr(emb_context, 'tolist') else list(emb_context)
                    val_list = [float(v) for v in val_list]
                    ctx_list = [float(v) for v in ctx_list]
                    score = cosine_sim(val_list, ctx_list)
                except Exception as exc:
                    logger.warning("SBERT relevance calculation failed: %s", exc)

        if self.bias_detection_enabled and self.governor is not None:
            try:
                bias_conf = float(self.governor._detect_unethical_content(value_text))
                if bias_conf > self.bias_threshold:
                    score *= 1.0 - min(bias_conf * 0.5, 0.3)
            except Exception as exc:
                logger.warning("Bias-aware relevance penalty failed: %s", exc)

        return round(max(0.0, min(float(score), 1.0)), 4)

    def _fallback_relevance_tfidf(self, text1: str, text2: str) -> float:
        tokens1 = self._preprocess(text1)
        tokens2 = self._preprocess(text2)
        if not tokens1 or not tokens2:
            return 0.0
        return self._cosine_similarity(self._calculate_tfidf(tokens1), self._calculate_tfidf(tokens2))

    def score_text_relevance(self, query_text: str, candidate_text: str) -> float:
        """Public, threshold-independent TF-IDF cosine score for text pairs.

        Used by offline curriculum enrichment to compare a known positive with
        scoped candidate negatives on the same numerical scale.  Unlike
        retrieve(), this method does not apply the global retrieval threshold,
        truncate top-k results, or perform cross-document search.
        """
        return float(self._fallback_relevance_tfidf(query_text, candidate_text))

    def _validate_with_safety(self, action_params: Dict, context: Optional[Dict] = None) -> bool:
        if not self.safety_check_callback:
            return True
        try:
            result = self.safety_check_callback(action_params, context or {})
            return bool(result.get("approved", False))
        except Exception as exc:
            logger.error("Safety validation failed: %s", exc)
            return False

    def register_safety_check(self, safety_check_callback: Callable):
        if not callable(safety_check_callback):
            raise TypeError("Safety callback must be callable")
        test_result = safety_check_callback(
            {"action": "test_validation"},
            {"context": "signature_verification"},
        )
        if not isinstance(test_result, dict) or "approved" not in test_result:
            raise ValueError("Callback must return dict with 'approved' key")
        self.safety_check_callback = safety_check_callback
        logger.info("Safety validation callback registered successfully")

    def _tokenizer(self):
        global _TOKENIZER_INSTANCE
        if _TOKENIZER_INSTANCE is not None:
            return _TOKENIZER_INSTANCE
        if not self.embedding_model:
            return None
        try:
            from transformers import AutoTokenizer  # type: ignore

            _TOKENIZER_INSTANCE = AutoTokenizer.from_pretrained(self.embedding_model)
            return _TOKENIZER_INSTANCE
        except Exception as exc:
            logger.warning("Tokenizer load failed: %s", exc)
            return None

    def finalize_retrieval_index(self) -> None:
        """
        Rebuild sparse TF-IDF state after bulk document ingestion.

        IDF depends on the final document count and document frequencies, so all
        document vectors must be calculated against the completed corpus.
        """

        with self._index_lock:
            self.doc_tf_idf_vectors.clear()
            self.doc_tfidf_norms.clear()
            self._tfidf_postings.clear()

            # Legacy dense vectors are deliberately discarded.
            self.doc_vectors.clear()
            for doc in self.knowledge_agent:
                doc_id = str(doc.get("doc_id", ""))
                if not doc_id:
                    continue

                tokens = doc.get("tokens", ())
                if not isinstance(tokens, Sequence):
                    continue

                vector = self._calculate_tfidf(list(tokens))
                self.doc_tf_idf_vectors[doc_id] = vector
                self.doc_tfidf_norms[doc_id] = math.sqrt(
                    sum(float(value) * float(value)
                        for value
                        in vector.values()
                    )
                )

                for term in vector:
                    self._tfidf_postings[term].add(doc_id)

            self.sorted_vocab = []
            self._vocab_dirty = True
            self._index_revision += 1

    # ------------------------------------------------------------------
    # Shared memory helpers
    # ------------------------------------------------------------------
    def _safe_shared_get(self, key: str, default: Any = None) -> Any:
        try:
            if hasattr(self.shared_memory, "get"):
                value = self.shared_memory.get(key)
                return default if value is None else value
        except Exception:
            return default
        return default

    def _safe_shared_set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        try:
            if hasattr(self.shared_memory, "set"):
                if ttl is not None:
                    self.shared_memory.set(key, value, ttl=ttl)
                else:
                    self.shared_memory.set(key, value)
        except TypeError:
            if hasattr(self.shared_memory, "set"):
                self.shared_memory.set(key, value)
        except Exception as exc:
            logger.warning("Shared memory set failed for %s: %s", key, exc)

    def _safe_shared_increment(self, key: str, amount: int) -> None:
        try:
            if hasattr(self.shared_memory, "increment"):
                self.shared_memory.increment(key, amount)
                return
        except Exception:
            pass
        current = self._safe_shared_get(key, 0)
        try:
            self._safe_shared_set(key, int(current) + amount)
        except Exception:
            pass

    def _safe_shared_publish(self, channel: str, payload: Any) -> None:
        try:
            if hasattr(self.shared_memory, "publish"):
                self.shared_memory.publish(channel, payload)
        except Exception as exc:
            logger.warning("Shared memory publish failed for %s: %s", channel, exc)

    def get_health_report(self) -> Dict[str, Any]:
        report = self.runtime_status()
        report["subsystems"] = self.orchestrator.health()
        report["retrieval"] = {
            "mode": self.retrieval_mode,
            "documents": self.total_documents,
            "cache_entries": len(self.knowledge_cache),
            "dense_model_ready": self.sbert_model is not None,
        }
        return report

    def shutdown(self) -> None:
        if not self._begin_shutdown():
            return
        try:
            if self._owns_orchestrator:
                self.orchestrator.stop()
        except Exception as exc:
            self._mark_runtime_degraded("persistence", "knowledge_orchestrator.stop", exc)
            logger.warning("Knowledge orchestrator shutdown is degraded: %s", exc)
        finally:
            try:
                if self._owns_monitor and hasattr(self.monitor, "stop_monitoring"):
                    self.monitor.stop_monitoring()
                if self._owns_governor and hasattr(self.governor, "stop_monitoring"):
                    self.governor.stop_monitoring()
                self._query_executor.shutdown(wait=False, cancel_futures=True)
            finally:
                self.operational_state = "stopped"
                self._transition_runtime_lifecycle(RuntimeLifecycle.STOPPED)


if __name__ == "__main__":  # pragma: no cover
    print("\n=== Running Knowledge Agent ===\n")
    printer.status("Init", "Knowledge Agent initialized", "success")
    from .collaborative.shared_memory import SharedMemory
    from .agent_factory import AgentFactory

    shared_memory = SharedMemory()
    agent_factory = AgentFactory()
    agent = KnowledgeAgent(shared_memory=shared_memory, agent_factory=agent_factory)

    loaded = agent.load_from_directory()
    printer.pretty("LOADER", f"Loaded {loaded} documents", "success" if loaded else "info")
    query = "AI ethics principles for autonomous systems"
    retriever = agent.retrieve(query=query, k=5)
    printer.status("RETRIEVE", retriever, "success" if retriever else "error")

    final = agent.finalize_retrieval_index()
    printer.status("FINAL  ", final, "success" if final else "error")
    print("\n=== Successfully ran the Knowledge Agent ===\n")