"""Advisory report from a typed result; wording that carries the notices lives in ``templates/legal_assessment.yaml``."""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping
from typing import Any

from .legal_types import load_template


class ReportBuilder:
    def __init__(self) -> None:
        self._t = load_template("legal_assessment.yaml")

    def notices(self, synthetic: bool) -> list[str]:
        return [self._t["notice"]] + ([self._t["synthetic_notice"]] if synthetic else [])

    def markdown(self, result: Mapping[str, Any]) -> str:
        h, out = self._t["headings"], [f"# {self._t['title']}", ""]
        for text in self.notices(bool(result["scope"].get("synthetic"))):
            out += [f"> {text}", ""]
        for section in self._t["sections"]:
            lines = getattr(self, f"_{section}")(result)
            if lines:
                out += [f"## {h[section]}", "", *lines, ""]
        return "\n".join(out)

    @staticmethod
    def _scope(r: Mapping[str, Any]) -> list[str]:
        c = r["context"]
        rows = [("Question", c["issue"]), ("Jurisdiction", c["jurisdiction"]), ("Event date", c["event_date"]), ("Assessed as of", c["assessment_date"]), ("Outcome", r["disposition"].replace("_", " "))]
        out = [f"- {k}: {_md(str(v)) if v else 'not given'}" for k, v in rows]
        return out + ([f"- {_md(r['scope']['reason'])}"] if r["scope"].get("reason") else [])

    def _conclusions(self, r: Mapping[str, Any]) -> list[str]:
        out = []
        for c in r["conclusions"]:
            out.append(f"- **{_md(c['statement'] or c['subject'])}**: {self._t['status_text'][c['status']]}. {_md(c['reason'][:1].upper() + c['reason'][1:])}.")
            for s in c["sources"]:
                out.append(f"  - {_md(s['authority_id'])}, {_md(s['provision_id'])}, version {_md(s['version'])}" + (f": \"{_md(s['quote'])}\"" if s["quote"] else ""))
            for p in c["settled_by"]:
                out.append(f"  - Prevails over {p['over']} ({p['principle'].replace('_', ' ')}; {_md(p['source'])})")
            out += [f"  - Note: {_md(q)}" for q in c["qualifications"]]
        return out

    @staticmethod
    def _open_questions(r: Mapping[str, Any]) -> list[str]:
        return [f"- {_md(q)}" for q in r["open_questions"]]

    @staticmethod
    def _conflicts(r: Mapping[str, Any]) -> list[str]:
        return [f"- {_md(c['subject'])}: {', '.join(c['because_of'])} against {', '.join(c['against']) or 'disputed facts'}" for c in r["conflicts"]]

    @staticmethod
    def _sources(r: Mapping[str, Any]) -> list[str]:
        return [f"- {_md(s['authority_id'])}: {_md(s['title'])} ({s['kind'].replace('_', ' ')}, {s['jurisdiction']}), {s['applicability']['status'].replace('_', ' ')}: {_md('; '.join(s['applicability']['reasons']))}" for s in r["sources"]]

    @staticmethod
    def _limitations(r: Mapping[str, Any]) -> list[str]:
        return [f"- {_md(f['message'])}" for f in r["findings"]]


def _md(text: str) -> str:
    """Source text inside Markdown: one line, no HTML or control delimiters."""
    return re.sub(r"([|`<>\\*])", r"\\\1", re.sub(r"\s+", " ", text).strip())


__all__ = ["ReportBuilder"]
