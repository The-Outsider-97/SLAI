# Pedagogy subsystem

Tutoring behind `PedagogyAgent` ([`src/agents/pedagogy_agent.py`](../pedagogy_agent.py)): what a learner knows, what to do next, and how sure that is.

It is not shown that people learn more with it. Its estimates come from a model with provisional parameters. They are not grades and must not decide about admission, placement or diagnosis.

## Layout

| File | Responsibility |
| --- | --- |
| `modules/assessment_engine.py` | Scoring of one response against a verified key or rubric, and feedback about goal, gap and next step. |
| `modules/exercise_designer.py` | Exercises whose answer was computed or reviewed, never guessed. |
| `modules/instructional_strategy.py` | The next teaching step: one bounded decision with its reason. |
| `modules/knowledge_tracing.py` | Bayesian Knowledge Tracing after Corbett & Anderson (1994), kept deterministic and transparent. |
| `modules/learner_model.py` | What is known about one learner per competency, and how well it is supported. |
| `modules/misconception_analysis.py` | Candidate explanations of wrong answers. One error never establishes a misconception. |
| `modules/review_scheduler.py` | Proposed review dates from independent answers: expanding, bounded intervals. |
| `pedagogy_analysis.py` | Progress of one learner towards the goals of one curriculum. General evaluation belongs to the Evaluation agent. |
| `pedagogy_curriculum.py` | Competency graph: prerequisites, order towards the goals, and gaps. |
| `pedagogy_engine.py` | Single entry point of the Pedagogy subsystem: one bounded operation per call. |
| `pedagogy_memory.py` | Learner records of a verified person, in the injected protected store (``SecureMemory``). |
| `pedagogy_session.py` | One tutoring session: lifecycle, current exercise, help used, revision and expiry. |
| `pedagogy_types.py` | Typed domain objects of the Pedagogy subsystem: competencies, exercises, knowledge-tracing parameters and settings. |
| `utils/config_loader.py` | The shared SLAI configuration loader, renamed for this subsystem (a test compares it with Negotiation's). |
| `utils/pedagogy_errors.py` | Structured exceptions of the SLAI Pedagogy subsystem (PED-1xxx codes). |
| `utils/pedagogy_helpers.py` | Domain helpers shared by the Pedagogy agent and subsystem: bound validation, probabilities and time. |

19 Python files including the initialisers; the limit is below 30.

## Operations

| Operation | Purpose |
| --- | --- |
| `build_curriculum` | Check competencies and prerequisites; report the order and where exercises are missing. |
| `design_exercise` | An exercise from a blueprint, with an answer computed by STEM. |
| `create_session` | Start as `guided_practice` or `independent_assessment`. |
| `assess_learner` | Queue one exercise for each competency nothing is known about. |
| `next_intervention` | One step: diagnose, practise, explain, review, check transfer, or say what is missing. |
| `submit_response`, `request_hint` | Score an answer; give the next hint. |
| `get_status`, `get_progress`, `get_due_reviews` | Read the session, the evidence and the proposed review dates. |
| `pause_session`, `resume_session`, `close_session` | Lifecycle. Sessions expire. |
| `delete_learner_data` | Remove everything stored about the signed-in learner. |

A typical lesson: `create_session` → `next_intervention` → `submit_response` → … → `get_progress`. `tests/agents/test_pedagogy_sessions.py` holds complete examples.

## What counts as evidence

* The answer key was computed by STEM or confirmed by the host's registry of reviewed exercises. Other exercises can be practised but prove nothing.
* The learner used no hint and had not finished this exercise before.
* The exercise is about one competency, or states which one it shows.
* An answer that cannot be read is not scored and costs nothing.

"Demonstrated" takes at least 5 independent answers on at least 3 exercises, 5 of the latest 6 right, and a model estimate of 0.95. Retention and transfer are reported separately, and transfer only counts after the skill itself was shown.

In an independent assessment there are no hints and no scores until it is closed. A hint given as an accommodation makes that answer assisted.

## What it reuses

| Need | Existing owner | How |
| --- | --- | --- |
| Computed answers and units | STEM | `StemDomainPort` |
| Explanations | Knowledge | `KnowledgeExplainer`; a teacher's own text comes first |
| Grading open answers | a host's grader | must stay inside the rubric and report its reliability |
| Calibration | `src/tuning` | `knowledge_tracing.calibration_evaluator` |
| Identity, storage, export, erasure | Governance, `SecureMemory` | `pedagogy_memory.py` |
| Reminders | the host | the agent proposes dates and sends nothing |

A host binds these with `bind_trusted_runtime`.

## Configuration

* `src/agents/base/configs/agents_config.yaml`, section `pedagogy_agent`: enablement, allowed operations, default tenant, shared summaries and runtime caps. Read by the agent only.
* `configs/pedagogy_config.yaml`: everything the subsystem decides with. Read by the subsystem only. Every key is required and checked; unknown keys are refused.
* The agent passes typed caps down. They can narrow a limit, never widen it.
* A session keeps the settings it started with. `reload` on the engine checks a new file first; a faulty one changes nothing.

## Privacy

Nothing is stored unless `persist` is set and the learner is verified. Answers are kept as digests, not as text. Logs and shared memory hold identifiers and counts, never answers, scores or competencies. Learners cannot see each other's sessions, also inside one tenant. No emotion, personality or learning style is inferred. Parental consent and school policy are the host's task.

## Research

The table says which idea a module applies. **The full papers were not studied for this implementation**; the methods follow their general published descriptions, and the thresholds are engineering choices. Check the originals before citing SLAI as an implementation of them.

| Source | Module |
| --- | --- |
| Corbett & Anderson 1994; *Knowledge Tracing: A Survey* 2023 | `modules/knowledge_tracing.py` |
| Wood, Bruner & Ross 1976 | `modules/instructional_strategy.py` |
| Hattie & Timperley 2007; Shute 2008 | feedback in `modules/assessment_engine.py` |
| Roediger & Karpicke 2006; Cepeda et al. 2006 | `modules/review_scheduler.py` |
| Bastani et al. 2025 | separation of assisted and independent work in `modules/learner_model.py` |

VanLehn 2011, Kulik & Fletcher 2016, Dunlosky et al. 2013 and Kestin et al. 2025 describe the field; none of them is evidence about SLAI.

## Measured

`python -m benchmarks.pedagogy.mastery`, on **simulated** learners who do not follow the tracing model:

| | Pedagogy | Baseline |
| --- | --- | --- |
| Log loss of the next answer | 0.541 | 0.630 (running average) |
| Ever called competent within 12 answers, though right only 30% of the time | 4% | 18% (three in a row) |
| The same, right 50% of the time | 30% | 57% |
| The same, right 90% of the time | 99% | 100% |

The first version of the rule called half-right learners competent in 64% of the runs and was tightened because of it, so the mastery rows are development data. A comparison with a Language + Knowledge tutor was not made: that workflow keeps no learner model to compare.

## Limits

* The tracing parameters are not calibrated on real learners. That takes consent, data and a study.
* A computed key is checked against the blueprint's calculation. If the prompt asks something else than the blueprint calculates, the key is wrong. A teacher has to read new blueprints.
* One wrong answer gives a hypothesis about a misconception, never a diagnosis.
* The mastery thresholds are a choice between extra practice and passing too early, not findings.

## Tests

```
python -m pytest tests/agents/test_pedagogy_modules.py tests/agents/test_pedagogy_sessions.py tests/agents/test_new_agent_architecture.py \
    tests/release/test_specification_legal_pedagogy_v26.py
```
