"""SLAI's agents inside SPT. An agent reads and proposes; the deck changes only when a person applies a proposal.

* **Reader Agent** reads a Word, PDF, Markdown, text or HTML file, and SPT lays its text out as slides.
* **Language Agent** tools (SLAI's spell checker, NLP engine and grammar processor) proofread titles, slide text and speaker notes,
  using SLAI Writer's checking layer when installed. English can use the providers directly.
* **Privacy Agent** looks for personal data and secrets before a deck is shared.
* **Provenance Agent** keeps a tamper-evident record of every change made from an agent's proposal.

Agents load on first use through :class:`~applications.tools.agents.AgentHub`, never at start-up, and run outside the editor's lock so
that editing carries on while one is loading. Results identify the providers that ran and any missing components.

The language model behind rewriting, summarising and translation is deliberately not offered here: see the README.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from hashlib import sha256
from pathlib import Path, PurePosixPath
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import RLock

from applications.tools.agents import AgentHub, AgentSpec
from applications.tools.errors import BadRequest, DependencyMissing
from applications.tools.storage import default_data_dir

from .outline import slides_from_text
from .review import MAX_FINDINGS, _splice, deck_texts, location  # retained imports for existing integrations

SPECS = (
    AgentSpec("reader", "Reader Agent", "reader_agent", "ReaderAgent", "slides from a document"),
    AgentSpec("spelling", "Language Agent spelling checker", "language.modules.spell_checker", "SpellChecker", "spelling"),
    AgentSpec("nlp", "Language Agent NLP engine", "language.nlp_engine", "NLPEngine", "grammar"),
    AgentSpec("grammar", "Language Agent grammar processor", "language.grammar_processor", "GrammarProcessor", "grammar"),
    AgentSpec("privacy", "Privacy Agent", "privacy_agent", "PrivacyAgent", "checking a deck before it is shared"),
    AgentSpec("provenance", "Provenance Agent", "provenance_agent", "ProvenanceAgent", "recording what agents changed"),
)
PROOFREADER = "applications.slai_writer.proofing"
DOCUMENT_TYPES = (".docx", ".pdf", ".md", ".txt", ".html")
LANGUAGES = ("en", "nl")
KINDS = {
    "email": "Email address",
    "phone": "Phone number",
    "ssn": "Social security number",
    "credit_card": "Card number",
    "ipv4": "Network address",
    "passport": "Passport number",
    "national_id": "Identity number",
    "date_of_birth": "Date that may be a birth date",
}


def make_hub(**options):
    hub = AgentHub(SPECS, **options)
    hub.register_factory("spelling", lambda module: module.SpellChecker())
    hub.register_factory("nlp", lambda module: module.NLPEngine())
    hub.register_factory(
        "grammar",
        lambda module: module.GrammarProcessor(rule_engine=hub.require("nlp").rule_engine),
    )
    return hub


def writer_present(module=PROOFREADER):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


class Assistant:
    def __init__(self, data_dir=None, hub=None, proofreader_module=PROOFREADER):
        self.hub = hub or make_hub()
        self.data_dir = Path(data_dir) if data_dir else None
        self.proofreader_module = proofreader_module
        self.lock = RLock()  # agents are used one request at a time
        self._proofreader = None

    def status(self):
        """Cheap: says which agents this SLAI checkout has, without loading any of them."""
        rows = []
        for key, spec in self.hub.specs.items():
            rows.append({"key": key, "label": spec.label, "purpose": spec.purpose, "present": self.hub.present(key)})
        return {"agents": rows, "document_types": list(DOCUMENT_TYPES), "health": self.hub.health(),
                "writer": writer_present(self.proofreader_module)}

    # ------------------------------------------------------------------------------------------- Reader Agent
    def read_document(self, name, raw):
        name = PurePosixPath(str(name).replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in DOCUMENT_TYPES:
            raise BadRequest("Choose a Word (.docx), PDF, Markdown, text or HTML file.")
        if not raw:
            raise BadRequest("That file is empty.")
        with self.lock, TemporaryDirectory(prefix="spt-read-") as folder:
            path = Path(folder) / ("document" + suffix)
            path.write_bytes(raw)
            agent = self.hub.require("reader")
            with self.hub.timed("Reader Agent", "parse") as call:
                answer = agent.perform_task(
                    {
                        "files": [str(path)],
                        "operation": "parse",
                        "include_documents": True,
                        "include_content": True,
                        "use_cache": False,
                    }
                )
                if not isinstance(answer, dict) or answer.get("status") not in {"ok", "partial"}:
                    raise BadRequest("The Reader Agent could not parse that document.")
                call["request_id"] = answer.get("request_id")
                documents = (answer.get("payload") or {}).get("documents") or []
                content = documents[0].get("content") if documents else None
                call["ok"] = isinstance(content, str) and bool(content.strip())
        if not isinstance(content, str) or not content.strip():
            raise BadRequest(
                "The Reader Agent found no text in that file. A scanned page is a picture and has none.",
                details={"status": str(answer.get("status"))},
            )
        slides, truncated = slides_from_text(content, suffix, Path(name).stem)
        if not slides:
            raise BadRequest("No usable headings or paragraphs were found in that document.")
        return {
            "id": token_hex(16),
            "truncated": truncated,
            "partial": answer["status"] == "partial",
            "name": name,
            "sha256": sha256(raw).hexdigest(),
            "slides": slides,
        }

    # ----------------------------------------------------------------------------------------- Language Agent
    def _writer_proofreader(self, root):
        if self._proofreader is None:
            try:
                module = importlib.import_module(self.proofreader_module)
            except ImportError as exc:
                if (
                    self.proofreader_module == PROOFREADER
                    and isinstance(exc, ModuleNotFoundError)
                    and exc.name in ("applications.slai_writer", PROOFREADER)
                ):
                    return None
                raise DependencyMissing(
                    "Proofreading uses SLAI Writer's checking layer, which was not found",
                    details={"reason": str(exc)},
                    hint="applications/slai_writer must be present in the SLAI folder.",
                ) from exc
            self._proofreader = module.Proofreader(
                slai_root=root,
                data_dir=default_data_dir("writer", "Writer"),
                spell_provider=lambda: self.hub.require("spelling"),
                grammar_provider=self._grammar,
            )
        return self._proofreader

    def _grammar(self, blocks):
        """SLAI's grammar processor as Writer's layer expects it: only concrete, localised, confident corrections."""
        nlp, grammar = self.hub.require("nlp"), self.hub.require("grammar")
        found = []
        with self.hub.timed("Language Agent", "grammar"):
            for block, text in blocks:
                parsed = nlp.analyze_text(text)
                result = grammar.analyze_tokens(
                    list(parsed.tokens or ()),
                    dependencies=list(parsed.dependencies or ()),
                    full_text_snippet=text,
                )
                for issue in result.issues or ():
                    span, replacement = issue.source_text_char_span, issue.replacement
                    if (issue.confidence or 0) < 0.8 or not replacement or not span:
                        continue
                    found.append(
                        {
                            "block": block,
                            "start": int(span[0]),
                            "end": int(span[1]) + 1,
                            "message": issue.description,
                            "replacement": replacement,
                            "confidence": issue.confidence,
                            "rule": str(getattr(issue, "rule_id", None) or issue.code),
                        }
                    )
        return found

    def _english(self, blocks, ignore):
        """Use the installed SLAI providers directly when the optional Writer package is absent."""
        providers, reasons, findings = [], [], []
        ignored = {word.casefold() for word in ignore}
        try:
            checker = self.hub.require("spelling")
            with self.hub.timed("Language Agent", "spelling"):
                for key, text, _ in blocks:
                    for check in checker.check_text(text, auto_correct=False).checks:
                        word = check.original
                        if (check.is_correct or not check.checkable or not check.span or not word.isalpha()
                                or not word.islower() or word.casefold() in ignored):
                            continue
                        start, end = check.span
                        if text[start:end] != word:
                            continue
                        suggestions = [s.word for s in check.suggestions[:3]]
                        if suggestions:
                            findings.append(dict(block=key, start=start, end=end, text=word, category="spelling",
                                                 message="Check this spelling.", suggestions=suggestions))
                    if len(findings) >= MAX_FINDINGS:
                        break
            providers.append("SLAI spell checker")
        except DependencyMissing as exc:
            reasons.append(exc.message)
        try:
            for issue in self._grammar([(key, text) for key, text, _ in blocks]):
                key, start, end = issue["block"], issue["start"], issue["end"]
                findings.append(dict(block=key, start=start, end=end, text=blocks[int(key)][1][start:end],
                                     message=issue["message"], category="grammar", suggestions=[issue["replacement"]]))
            providers.append("SLAI grammar processor")
        except DependencyMissing as exc:
            reasons.append(exc.message)
        if not providers:
            raise DependencyMissing("No English checking provider could load", details={"reason": ". ".join(reasons)})
        return findings[:MAX_FINDINGS], providers, reasons, len(findings) >= MAX_FINDINGS, []

    def proofread(self, texts, revision, *, root, language="en", ignore=(), proposal=None):
        if language not in LANGUAGES:
            raise BadRequest("Proofreading is available for English and Dutch.")
        blocks = [(str(i), item["text"], "heading" if item["where"] in {"title", "deck"} else "paragraph")
                  for i, item in enumerate(texts)]
        if not blocks:
            raise BadRequest("There is no text in this scope to proofread.")
        with self.lock:
            checker = self._writer_proofreader(root)
            if checker is None:
                if language != "en":
                    raise DependencyMissing("Dutch proofreading needs SLAI Writer in applications/slai_writer.")
                raw, providers, reasons, truncated, skipped = self._english(blocks, ignore)
            else:
                reasons = []
                if language == "en":
                    try:
                        self.hub.require("spelling")
                    except DependencyMissing as exc:
                        reasons.append(f"{exc.message}.")
                with self.hub.timed("SLAI Writer", "proofread") as call:
                    result = checker.check(blocks, language=language, kinds=("spelling", "grammar"), known_words=ignore)
                    call["ok"] = getattr(result, "available", True)
                raw, providers, truncated = result.issues, result.providers, result.truncated
                skipped = getattr(result, "skipped", [])
                if result.reason:
                    reasons.append(result.reason)

        issues, seen = [], set()
        ignored = {word.casefold() for word in ignore}
        for issue in raw:
            if issue["text"].casefold() in ignored:
                continue
            block = int(issue["block"])
            if not 0 <= block < len(texts):
                raise BadRequest("The language provider returned an unknown text block.")
            item = texts[block]
            text, start, end = item["text"], issue["start"], issue["end"]
            if not (0 <= start < end <= len(text) and text[start:end] == issue["text"]):
                raise BadRequest("The language provider returned a correction outside its source text.")
            options = list(dict.fromkeys(s for s in issue["suggestions"] if isinstance(s, str) and s != issue["text"]))
            key = (block, start, end, tuple(options))
            if key in seen:
                continue
            seen.add(key)
            issues.append({
                **location(item), "id": str(len(issues)), "word": issue["text"], "message": issue["message"],
                "offset": item.get("offset", 0) + len(text[:start].encode("utf-16-le")) // 2,
                "suggestions": options, "context": [text[max(0, start - 32):start], text[end:end + 32]],
                "category": issue["category"], "_block": block, "_start": start, "_end": end,
            })
        report_id = token_hex(16)
        if proposal is not None:
            proposal.update(id=report_id, revision=revision, texts=texts, issues=issues, language=language,
                            providers=providers)
        return {
            "report_id": report_id, "total": len(texts),
            "issues": [{k: v for k, v in i.items() if not k.startswith("_")} for i in issues],
            "providers": providers, "reason": " ".join(reasons) or None, "truncated": truncated,
            "direct": checker is None,
            "skipped": [{**location(texts[int(i["block"])]), "message": i["reason"]} for i in skipped[:MAX_FINDINGS]],
            "skipped_count": len(skipped),
        }

    # ------------------------------------------------------------------------------------------ Privacy Agent
    def privacy(self, texts):
        """Respect DataID's collection and result limits. Never echo excerpts of private text."""
        findings, seen, scanned, limited = [], set(), 0, False
        with self.lock:
            detector = self.hub.require("privacy").data_id
            batch = min(128, getattr(detector, "max_collection_items", 128))
            if batch < 1:
                raise BadRequest("The Privacy Agent cannot scan any entries with its current limits.")
            for offset in range(0, len(texts), batch):
                payload = {f"k{i}": texts[i]["text"] for i in range(offset, min(offset + batch, len(texts)))}
                with self.hub.timed("Privacy Agent", "identify_entities") as call:
                    result = detector.identify_entities(payload)
                    entities, tags = result["detected_entities"], result["sensitive_attributes"]
                    count = result.get("scanned_nodes", 0)
                    if type(count) is not int or count < 0 or count > len(payload):
                        raise BadRequest("The Privacy Agent returned an invalid scan count.")
                    scanned += count
                    if (count < len(payload) or len(entities) >= getattr(detector, "max_matches", float("inf"))
                            or len(tags) >= getattr(detector, "max_attribute_tags", float("inf"))):
                        limited = True
                    call["ok"] = count == len(payload)
                    for group, records in (("entity_type", entities), ("attribute", tags)):
                        for row in records:
                            match = re.fullmatch(r"(?:root\.)?(k\d+)", row["path"])
                            if not match or match[1] not in payload:
                                raise BadRequest("The Privacy Agent returned an unknown text location.")
                            index, code = int(match[1][1:]), row[group]
                            key = (index, group, code)
                            if key in seen:
                                continue
                            if len(findings) >= MAX_FINDINGS:
                                limited = True
                                continue
                            seen.add(key)
                            label = KINDS.get(code, code.replace("_", " ").capitalize())
                            if group == "attribute":
                                label = f"Mentions {code.replace('_', ' ')} details"
                            findings.append({**location(texts[index]), "kind": label, "preview": None,
                                             "severity": row.get("severity")})
        findings.sort(key=lambda f: f["slide_number"])
        return {"findings": findings, "scanned": scanned, "total": len(texts), "truncated": limited}

    # --------------------------------------------------------------------------------------- Provenance Agent
    def _ledger(self):
        if self.data_dir is None:
            raise DependencyMissing("There is no data folder to keep the record in")
        agent = self.hub.require("provenance")
        return agent, agent.audit_ledger(self.data_dir / "agent_changes.jsonl")

    def record(self, kind, agent_id, document_id, before, after, payload):
        """Note a change made from an agent's proposal. The change has happened either way, so a failure is reported, not raised."""
        try:
            with self.lock:
                agent, ledger = self._ledger()
                with self.hub.timed("Provenance Agent", "record_audit_event"):
                    outcome = agent.record_audit_event(
                        ledger,
                        event_id=token_hex(16),
                        kind=kind,
                        actor={"id": agent_id, "type": "system" if agent_id == "slai.writer" else "ai"},
                        subject={"deck": document_id},
                        revision={"before": before, "after": after},
                        payload=payload,
                    )
            if isinstance(outcome, dict) and outcome.get("mirrored") is False:
                return {"recorded": True, "mirrored": False, "reason": "The provenance store could not mirror this entry."}
            return {"recorded": True}
        except Exception as exc:  # noqa: BLE001 - the reason is shown to the person
            return {"recorded": False, "reason": getattr(exc, "message", None) or str(exc)}

    def history(self, document_id):
        with self.lock:
            agent, ledger = self._ledger()
            with self.hub.timed("Provenance Agent", "verify_audit") as call:
                verdict = agent.verify_audit(ledger)
                if not verdict.get("ok"):
                    call["ok"] = False
                    return {"intact": False, "records": []}
                records = [r for r in ledger.records() if r.get("subject", {}).get("deck") == document_id]
        return {
            "intact": True,
            "records": [
                {"at": r["ts"], "kind": r["kind"], "agent": r["actor"]["id"],
                 "revision": r.get("revision"), "detail": r["payload"]}
                for r in reversed(records[-50:])
            ],
        }
