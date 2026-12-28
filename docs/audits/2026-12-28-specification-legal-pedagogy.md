# Specification, Legal and Pedagogy agents

- **Date:** 28 December 2026
- **Base:** `SLAI-v.2.5` at `a6622e0b`, plus the uncommitted Governance work of 26 December on the desktop
- **Result:** three registered agents; the factory now has 38. Not committed, not independently reviewed, not declared ready for production

## What was added

| | Specification | Legal | Pedagogy |
| --- | --- | --- | --- |
| Operations | 20 | 12 | 14 |
| Python files in the package (limit) | 17 (below 25) | 20 (below 25) | 19 (below 30) |
| Documentation | [README](../../src/agents/specification/README.md) | [README](../../src/agents/legal/README.md) | [README](../../src/agents/pedagogy/README.md) |

Shared by the three, to avoid three copies: `src/agents/base/utils/request_validation.py`, `src/agents/base/modules/trusted_scope.py`, `src/agents/base/modules/protected_records.py` and `src/utils/normative_text.py`.

## Tests

Linux, Python 3.12, CPU:

```
QT_QPA_PLATFORM=offscreen python -m pytest -q -p no:cacheprovider --continue-on-collection-errors --timeout=300 -rfE tests
```

| | Passed | Failed | Skipped |
| --- | --- | --- | --- |
| Before (untouched copy) | 4890 | 17 | 81 |
| After | 5217 | 1 | 73 |

The 297 new tests also pass on Python 3.13 (Linux), the version of the desktop.

Sixteen of the earlier failures came from optional 3D packages that were missing in that environment; they pass with those packages installed. The remaining failure, `tests/test_reader_isolation.py::test_memory_limit_is_enforced_in_the_worker_process`, also fails without this change: the test environment does not enforce the memory limit.

The new tests run with the real factory, Governance in its enforcing profile with signed identities, `OversightManager`, `SecureMemory`, Provenance, Negotiation, Communication, Knowledge, STEM and z3.

## Defects found by measuring

| Found by | Defect | Now |
| --- | --- | --- |
| Specification benchmark | "Niemand mag ..." (nobody may) was read as a permission | Read as a prohibition, in five languages |
| Specification benchmark | "8 °C." did not end a sentence, so two requirements became one | Two requirements |
| Legal benchmark | A duty of the landlord confirmed the same duty of the tenant | A verdict needs the same subject and the same words |
| Pedagogy benchmark | Learners who were right half the time were called competent in 64% of the runs | 30%, with 5 of the latest 6 answers right as a condition |
| Session tests | A mastered competency hid a later one that still needed work | All competencies are considered |
| Session tests | Transfer could be claimed before the skill was shown | Only after mastery |

## Open gates

- **Legal:** no conclusions about real law. That needs a qualified reviewer per jurisdiction and norm set. No public data set or expert-reviewed case was used.
- **Pedagogy:** parameters are not calibrated on real learners, and there is no evidence of learning gains.
- **Specification:** no brief was reviewed by an independent requirements engineer. About one rule in five was missed on unseen sentences.
- **Benchmarks:** small, invented and labelled by the author. No comparison with trained language models was made.
- **Research:** the full papers were not studied; the methods follow their general published descriptions.
- **Review:** independent code, security, legal and educational review.
- **Platform:** not run natively on Windows. No GitHub CI run.
