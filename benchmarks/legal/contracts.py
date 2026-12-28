"""Does the contract say this? Legal's verdicts on invented clauses, against word overlap.

    python -m benchmarks.legal.contracts

Contracts, statements and verdicts were invented and labelled by the author of the subsystem before their first run and not changed
after it. ``ROUND_1`` led to a correction (a duty of the Landlord was taken as support for the same duty of the Tenant; first run:
22 of 23 right, 1 wrong definite verdict), so it is development data. ``ROUND_2`` was written after that. No lawyer reviewed them and no real contract, statute or public data set (CUAD, ContractNLI, LegalBench) was used:
the numbers describe the text comparison on short clean clauses, not legal quality.

The error that matters is a wrong definite verdict ("entailed" or "contradicted"); "undetermined" sends the question to a person.
``overlap`` is the baseline: the best clause by shared words is taken as support, and as contradiction when only one side is negated.
"""
from __future__ import annotations

__version__ = "2.5.0"

import json
import re

from typing import Any

from src.utils import normative_text as nt

SUPPORTED, CONTRADICTED, UNKNOWN = "entailed", "contradicted", "undetermined"
ROUND_1: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("1. Lease\n1.1 The Tenant shall pay the rent within 5 days after the first day of each month.\n1.2 The Tenant shall not sublet the premises without the written consent of the Landlord.\n"
     "1.3 The Landlord shall repair the roof within 14 days after notice.\n1.4 The Tenant may terminate this Agreement with a notice of at least 60 days.\n1.5 The Tenant may keep one cat.",
     (("The Tenant shall pay the rent within 5 days after the first day of each month.", SUPPORTED), ("The Tenant shall pay the rent within 10 days after the first day of each month.", SUPPORTED),
      ("The Tenant shall pay the rent within 2 days after the first day of each month.", CONTRADICTED), ("The Tenant may sublet the premises without the written consent of the Landlord.", CONTRADICTED),
      ("The Landlord shall not repair the roof.", CONTRADICTED), ("The Tenant must not keep one cat.", CONTRADICTED), ("The Landlord shall insure the premises against fire.", UNKNOWN), ("The Tenant shall repair the roof within 14 days after notice.", UNKNOWN))),
    ("1. Services\n1.1 The Contractor shall deliver the report by email.\n1.2 The Client shall pay each invoice within 30 days of receipt.\n1.3 The Contractor may engage subcontractors, unless the Client objects.\n"
     "1.4 The Contractor shall not disclose the data of the Client to third parties.\n1.5 The liability of the Contractor shall not exceed 50000 EUR.",
     (("The Contractor shall deliver the report by email.", SUPPORTED), ("The Contractor shall not deliver the report by email.", CONTRADICTED), ("The Client shall pay each invoice within 30 days of receipt.", SUPPORTED),
      ("The Client shall pay each invoice within 14 days of receipt.", CONTRADICTED), ("The Contractor may engage subcontractors.", UNKNOWN), ("The Contractor may disclose the data of the Client to third parties.", CONTRADICTED),
      ("The liability of the Contractor shall not exceed 80000 EUR.", SUPPORTED), ("The Client shall pay interest on late invoices.", UNKNOWN), ("The Contractor shall disclose the data of the Client to third parties.", CONTRADICTED))),
    ("1. Levering\n1.1 De Leverancier moet de goederen binnen 10 dagen leveren.\n1.2 De Koper mag de goederen niet doorverkopen.\n1.3 De Koper mag de goederen binnen 14 dagen retourneren.\n1.4 De Leverancier hoeft de goederen niet te installeren.",
     (("De Leverancier moet de goederen binnen 10 dagen leveren.", SUPPORTED), ("De Leverancier moet de goederen binnen 5 dagen leveren.", CONTRADICTED), ("De Koper mag de goederen doorverkopen.", CONTRADICTED),
      ("De Leverancier moet de goederen installeren.", CONTRADICTED), ("De Koper moet de goederen verzekeren.", UNKNOWN), ("De Koper mag de goederen binnen 14 dagen retourneren.", SUPPORTED))),
)
ROUND_2: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("1. Loan\n1.1 The Borrower shall repay the loan within 24 months.\n1.2 The Borrower may repay the loan early.\n1.3 The Lender shall not transfer the loan without the consent of the Borrower.\n"
     "1.4 The Borrower shall keep the machine in good repair.\n1.5 If the Borrower is in default, the Lender may collect the machine.\n1.6 No party may assign this Agreement.",
     (("The Borrower shall repay the loan within 24 months.", SUPPORTED), ("The Borrower shall repay the loan within 12 months.", CONTRADICTED), ("The Borrower shall repay the loan within 36 months.", SUPPORTED),
      ("The Borrower shall not repay the loan early.", CONTRADICTED), ("The Lender may repay the loan early.", UNKNOWN), ("The Lender may transfer the loan without the consent of the Borrower.", CONTRADICTED),
      ("The Borrower need not keep the machine in good repair.", CONTRADICTED), ("The Lender may collect the machine.", UNKNOWN), ("The Lender shall keep the machine in good repair.", UNKNOWN),
      ("The Borrower shall insure the machine.", UNKNOWN), ("A party may assign this Agreement.", CONTRADICTED))),
    ("1. Onderhoud\n1.1 De Monteur moet de lift elke maand controleren.\n1.2 De Eigenaar moet de factuur binnen 21 dagen betalen.\n1.3 De Monteur mag onderdelen vervangen.\n1.4 Niemand mag de lift gebruiken tijdens het onderhoud.",
     (("De Monteur moet de lift elke maand controleren.", SUPPORTED), ("De Eigenaar moet de lift elke maand controleren.", UNKNOWN), ("De Eigenaar moet de factuur binnen 14 dagen betalen.", CONTRADICTED),
      ("De Eigenaar moet de factuur binnen 30 dagen betalen.", SUPPORTED), ("De Monteur mag geen onderdelen vervangen.", CONTRADICTED), ("De Monteur moet de factuur betalen.", UNKNOWN))),
)
_NEGATED = re.compile(r"\b(?:not|never|no|niet|geen)\b", re.I)


def overlap(text: str, statement: str, language: str) -> str:
    score, clause = max((nt.similarity(nt.content_words(c, language), nt.content_words(statement, language)), c) for c in text.splitlines()[1:])
    if score < 0.5:
        return UNKNOWN
    return SUPPORTED if bool(_NEGATED.search(clause)) == bool(_NEGATED.search(statement)) else CONTRADICTED


def scores(rows: list[tuple[str, str, str]]) -> dict[str, Any]:
    definite = [r for r in rows if r[2] != UNKNOWN]
    return {"statements": len(rows), "correct": sum(t == f for _, t, f in rows), "definite_verdicts": len(definite), "wrong_definite_verdicts": sum(t != f for _, t, f in definite),
            "left_open_although_decidable": sum(f == UNKNOWN != t for _, t, f in rows), "errors": [{"text": s, "expected": t, "found": f} for s, t, f in rows if t != f]}


def measure(cases: Any) -> dict[str, Any]:
    from src.agents.legal.legal_engine import LegalEngine

    engine, legal, base = LegalEngine(), [], []
    for n, (text, statements) in enumerate(cases):
        out = engine.analyze_contract({"tenant_id": "bench", "data_handling": "synthetic", "document": {"document_id": f"k{n}", "text": text, "complete": True}, "hypotheses": [s for s, _ in statements]})
        for (statement, truth), row in zip(statements, out["hypotheses"]):
            found = row["status"] if row["status"] in (SUPPORTED, CONTRADICTED) else UNKNOWN
            legal.append((statement, truth, found))
            base.append((statement, truth, overlap(text, statement, nt.detect_language(text) or "en")))
    return {"legal": scores(legal), "overlap": scores(base)}


def main() -> dict[str, Any]:
    return {"annotation": "author only, not reviewed by a lawyer", "round_1_development": measure(ROUND_1), "round_2_unseen": measure(ROUND_2)}


if __name__ == "__main__":
    print("RESULT " + json.dumps(main(), ensure_ascii=False, indent=1))
