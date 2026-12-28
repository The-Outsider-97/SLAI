"""Logical-correctness tests for the six reasoning strategies, built around counterexamples.

Every test targets a way the strategy used to return a *wrong* answer (an unsound deduction,
a spurious "pattern", a vacuous validation, a template reported as an explanation, ...).
Run from the repository root:  python -m unittest tests.test_reasoning_logic_soundness
"""
from __future__ import annotations

import random
import unittest

from src.agents.reasoning.types import (
    ReasoningAbduction, ReasoningAnalogical, ReasoningCauseAndEffect, ReasoningDecompositional,
    ReasoningDeductive, ReasoningInductive,
)
from src.agents.reasoning.types.reasoning_inductive import correlation_p_value
from src.agents.reasoning.utils.reasoning_errors import ReasoningValidationError


def prove(premises, hypothesis, context=None, **attrs):
    engine = ReasoningDeductive()
    for name, value in attrs.items():
        setattr(engine, name, value)
    return engine.perform_reasoning(list(premises), hypothesis, context or {})


class DeductionSoundnessTests(unittest.TestCase):
    def test_deduction_soundness(self) -> None:
        # A or B or C, not A  does NOT entail B.  (It entails  B or C.)
        with self.subTest("nary disjunctive syllogism does not derive single options"):
            premises = ["x is red or x is green or x is blue", "not x is red"]
            self.assertFalse(prove(premises, "x is green")["proven"])
            self.assertFalse(prove(premises, "x is blue")["proven"])
            self.assertEqual(prove(premises, "x is green")["verdict"], "undetermined")
            self.assertTrue(prove(premises, "x is green or x is blue")["proven"])
        with self.subTest("disjunctive syllogism resolves when one option remains"):
            premises = ["x is red or x is green or x is blue", "not x is red", "not x is green"]
            self.assertTrue(prove(premises, "x is blue")["proven"])
        with self.subTest("two way disjunctive syllogism still works"):
            premises = ["system is stable or system is degraded", "not system is stable"]
            self.assertTrue(prove(premises, "system is degraded")["proven"])
        # No ex falso: refuting every disjunct must not 'prove' an arbitrary disjunct.
        with self.subTest("all options refuted derives nothing"):
            premises = ["x is red or x is blue", "not x is red", "not x is blue"]
            self.assertFalse(prove(premises, "x is red")["proven"])
            self.assertFalse(prove(premises, "x is green")["proven"])
        with self.subTest("elliptical coordination is not a clausal disjunction"):
            result = prove(["alice likes tea or coffee", "not alice likes tea"], "coffee")
            self.assertFalse(result["proven"])
        # 'Socrates has a dog' + 'all dogs are loyal' used to prove 'Socrates is loyal'.
        with self.subTest("possession is not class membership"):
            self.assertFalse(prove(["socrates has a dog", "all dogs are loyal"], "socrates is loyal")["proven"])
            self.assertTrue(prove(["rex is a dog", "all dogs are loyal"], "rex is loyal")["proven"])
        # Each rule application multiplied certainty by 0.95, so a valid 6-step proof scored 0.735 < 0.85.
        with self.subTest("valid long chain is not discounted by length"):
            premises = ["a0"] + [f"if a{i} then a{i + 1}" for i in range(6)]
            result = prove(premises, "a6")
            self.assertTrue(result["proven"])
            self.assertEqual(result["certainty"], 1.0)
            self.assertEqual(result["verdict"], "entailed")
        with self.subTest("decay remains available as explicit opt in"):
            premises = ["a0"] + [f"if a{i} then a{i + 1}" for i in range(6)]
            result = prove(premises, "a6", apply_rule_decay=True)
            self.assertLess(result["certainty"], 1.0)

    def test_deduction_soundness_2(self) -> None:
        with self.subTest("certainty is limited by weakest premise"):
            premises = ["all humans are mortal", "socrates is human"]
            context = {"evidence": [{"content": "socrates is human", "confidence": 0.6}]}
            result = prove(premises, "socrates is mortal", context)
            self.assertFalse(result["proven"])
            self.assertAlmostEqual(result["certainty"], 0.6, places=6)
            self.assertEqual(result["verdict"], "entailed_low_confidence")
        # The cache key omitted evidence, so the second call returned the first call's answer.
        with self.subTest("cache does not ignore evidence"):
            engine = ReasoningDeductive()
            premises = ["all humans are mortal", "socrates is human"]
            high = engine.perform_reasoning(premises, "socrates is mortal", {"evidence": [{"content": "socrates is human", "confidence": 0.95}]})
            low = engine.perform_reasoning(premises, "socrates is mortal", {"evidence": [{"content": "socrates is human", "confidence": 0.1}]})
            self.assertTrue(high["proven"])
            self.assertFalse(low["proven"])
            self.assertIsNot(high, low)
        with self.subTest("cached result is a private copy"):
            engine = ReasoningDeductive()
            premises = ["all humans are mortal", "socrates is human"]
            first = engine.perform_reasoning(premises, "socrates is mortal", {})
            first["proven"] = "tampered"
            second = engine.perform_reasoning(premises, "socrates is mortal", {})
            self.assertIs(second["proven"], True)
        with self.subTest("hypothesis that is a premise is entailed"):
            result = prove(["it is raining"], "it is raining")
            self.assertTrue(result["proven"])
        with self.subTest("premise contradicting hypothesis refutes it even if unused"):
            result = prove(["it is raining", "the sky is blue"], "it is not raining")
            self.assertFalse(result["proven"])
            self.assertEqual(result["verdict"], "refuted")
        # An unsupported hypothesis used to be reported with certainty 0.25.
        with self.subTest("underivable hypothesis has zero certainty"):
            result = prove(["socrates is human"], "plato is wise")
            self.assertEqual(result["certainty"], 0.0)
            self.assertEqual(result["verdict"], "undetermined")
        with self.subTest("inconsistent premises are reported not exploited"):
            result = prove(["it rains", "not it rains", "if it rains then ground is wet"], "ground is wet")
            self.assertFalse(result["proven"])
            self.assertEqual(result["verdict"], "inconsistent")
            self.assertEqual(result["stop_reason"], "inconsistent_premises")
        with self.subTest("non strict mode still refuses to prove from contradiction"):
            result = prove(["it rains", "not it rains"], "it rains", strict_inputs=False)
            self.assertFalse(result["proven"])
            self.assertEqual(result["verdict"], "inconsistent")

    def test_deduction_soundness_3(self) -> None:
        with self.subTest("budget exhaustion is reported"):
            premises = ["a0"] + [f"if a{i} then a{i + 1}" for i in range(40)]
            result = prove(premises, "a40", max_steps=5)
            self.assertFalse(result["proven"])
            self.assertTrue(result["truncated"])
            self.assertEqual(result["stop_reason"], "step_budget_exhausted")
        with self.subTest("malformed optional context never raises untyped errors"):
            premises = ["all humans are mortal", "socrates is human"]
            for context in ({"known_falsehoods": None}, {"known_falsehoods": 5}, {"evidence": "oops"}, {"evidence": 7}):
                prove(premises, "socrates is mortal", context)
        with self.subTest("known falsehood premise is rejected"):
            result = prove(["all humans are mortal", "socrates is human"], "socrates is mortal",
                           {"known_falsehoods": ["socrates is human"]})
            self.assertFalse(result["proven"])
        with self.subTest("large premise set is fast"):
            import time
            premises = [f"entity{i} is a thing{i}" for i in range(250)]
            started = time.monotonic()
            result = prove(premises, "entity3 is a thing3")
            self.assertTrue(result["proven"])
            self.assertLess(time.monotonic() - started, 5.0)  # was ~1 s on a quiet machine; 5 s is a CI-noise guard

    def test_contradiction_index_matches_exhaustive_pairwise_definition(self) -> None:
        """The linear-time detector must find exactly the pairs the O(n^2) definition finds."""
        engine = ReasoningDeductive()
        rng = random.Random(17)
        subjects, predicates = ["x", "y", "z"], ["red", "blue", "big", "small"]
        for _ in range(60):
            statements = []
            for _ in range(rng.randint(2, 12)):
                s, p = rng.choice(subjects), rng.choice(predicates)
                form = rng.choice(["{s} is {p}", "{s} is not {p}", "not {s} is {p}", "not {s} {p}", "{s} {p}"])
                statements.append(form.format(s=s, p=p))
            canonical = [engine._canonical_text(t) for t in statements]
            expected = set()
            for i, left in enumerate(canonical):
                for right in canonical[i + 1:]:
                    kind = engine._contradiction_type(left, right)
                    if kind:
                        expected.add((frozenset((left, right)), kind))
            found = {(frozenset((a, b)), kind) for a, b, kind in engine.identify_contradictions(statements)}
            self.assertEqual(found, expected, statements)


class InductionSoundnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ReasoningInductive()

    def pattern_types(self, result):
        return [p["type"] for p in result["supporting_data"]["patterns_identified"]]

    def test_index_derived_order_is_not_a_temporal_pattern(self) -> None:
        """Timestamps assigned from list position are always increasing and regular: 'temporal_order' for ANY list."""
        for observations in (["a", "b", "c", "d", "e", "f"], [{"content": {"v": i % 2}} for i in range(8)]):
            result = ReasoningInductive().perform_reasoning(observations, {})
            kinds = self.pattern_types(result)
            self.assertNotIn("temporal_order", kinds)
            self.assertNotIn("periodic", kinds)

    def test_explicit_regular_timestamps_are_a_temporal_pattern(self) -> None:
        observations = [{"content": {"v": 1}, "timestamp": 10 * i} for i in range(8)]
        kinds = self.pattern_types(ReasoningInductive().perform_reasoning(observations, {}))
        self.assertIn("temporal_order", kinds)
        self.assertIn("periodic", kinds)

    def test_random_noise_is_rarely_declared_valid(self) -> None:
        """~25% of 5-point noise series pass an R^2>=0.4 gate; the slope significance test caps it near alpha."""
        rng = random.Random(1234)
        valid = 0
        trials = 200
        for _ in range(trials):
            observations = [{"content": {"v": rng.random()}} for _ in range(8)]
            if ReasoningInductive().perform_reasoning(observations, {})["validation"]["is_valid"]:
                valid += 1
        self.assertLessEqual(valid / trials, 0.10)

    def test_true_linear_trend_is_still_found(self) -> None:
        observations = [{"content": {"temp": 20 + 2 * i, "kind": "sunny"}, "source": f"s{i % 3}"} for i in range(8)]
        result = ReasoningInductive().perform_reasoning(observations, {})
        self.assertIn("numeric_trend", self.pattern_types(result))
        self.assertTrue(result["predictions"])

    def test_dict_keys_are_not_content_tokens(self) -> None:
        observations = [{"content": {"v": i * 0.37}} for i in range(8)]
        result = ReasoningInductive().perform_reasoning(observations, {})
        self.assertNotIn("recurring_content_token", self.pattern_types(result))

    def test_stopwords_are_not_recurring_content(self) -> None:
        texts = ["the cat sat on the mat", "the dog ran to the park", "the bird flew over the tree",
                 "the fish swam in the pond", "the cow ate the grass"]
        result = ReasoningInductive().perform_reasoning(texts, {})
        tokens = [p.get("value") for p in result["supporting_data"]["patterns_identified"]]
        self.assertNotIn("the", tokens)

    def test_token_frequency_is_document_frequency(self) -> None:
        """One verbose observation repeating a word must not make it 'recurring across observations'."""
        observations = ["spam spam spam spam spam spam spam spam", "alpha", "beta", "gamma", "delta", "epsilon"]
        result = ReasoningInductive().perform_reasoning(observations, {})
        self.assertNotIn("spam", [p.get("value") for p in result["supporting_data"]["patterns_identified"]])

    def test_holdout_that_contradicts_the_trend_fails_validation(self) -> None:
        """The holdout test scored predictions generated from the holdout itself, so it could not fail."""
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        bad_holdout = [{"content": {"v": 5}}, {"content": {"v": 4}}, {"content": {"v": 3}}]
        result = ReasoningInductive().perform_reasoning(train, {"holdout_data": bad_holdout})
        tests = {t["test"]: t for t in result["validation"]["tests"]}
        self.assertFalse(tests["predictive_accuracy"]["result"])
        self.assertFalse(result["validation"]["is_valid"])

    def test_holdout_that_continues_the_trend_passes(self) -> None:
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        good_holdout = [{"content": {"v": 10 + 2 * i}} for i in range(8, 11)]
        result = ReasoningInductive().perform_reasoning(train, {"holdout_data": good_holdout})
        tests = {t["test"]: t for t in result["validation"]["tests"]}
        self.assertTrue(tests["predictive_accuracy"]["result"])
        self.assertEqual(result["validation"]["evidence_level"], "holdout")

    def test_untestable_holdout_fails_closed(self) -> None:
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        unrelated = [{"content": {"other": 1}}, {"content": {"other": 2}}]
        result = ReasoningInductive().perform_reasoning(train, {"holdout_data": unrelated})
        tests = {t["test"]: t for t in result["validation"]["tests"]}
        self.assertFalse(tests["predictive_accuracy"]["result"])
        self.assertFalse(tests["predictive_accuracy"]["testable"])

    def test_in_sample_validation_is_labelled(self) -> None:
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        result = ReasoningInductive().perform_reasoning(train, {})
        self.assertEqual(result["validation"]["evidence_level"], "in_sample")

    def test_extrapolations_are_not_marked_validated(self) -> None:
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        for prediction in ReasoningInductive().perform_reasoning(train, {})["predictions"]:
            self.assertFalse(prediction["validated"])

    def test_cached_result_is_a_private_copy(self) -> None:
        engine = ReasoningInductive()
        train = [{"content": {"v": 10 + 2 * i}} for i in range(8)]
        first = engine.perform_reasoning(train, {})
        first["theory"]["theory"] = "tampered"
        second = engine.perform_reasoning(train, {})
        self.assertNotEqual(second["theory"]["theory"], "tampered")

    def test_non_mapping_context_is_a_typed_error(self) -> None:
        with self.assertRaises(ReasoningValidationError):
            ReasoningInductive().perform_reasoning([1, 2, 3, 4, 5, 6], ["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_correlation_p_value_matches_reference_values(self) -> None:
        # Two-sided critical values from standard t tables.
        self.assertAlmostEqual(correlation_p_value(0.8783, 5), 0.05, delta=0.002)
        self.assertAlmostEqual(correlation_p_value(0.5, 10), 0.1411, delta=0.002)
        self.assertAlmostEqual(correlation_p_value(0.9, 3), 0.2871, delta=0.002)
        self.assertAlmostEqual(correlation_p_value(0.0, 20), 1.0, delta=1e-9)
        self.assertEqual(correlation_p_value(1.0, 20), 0.0)
        self.assertEqual(correlation_p_value(0.99, 2), 1.0)  # two points always fit a line


class AbductionSoundnessTests(unittest.TestCase):
    def test_abduction_soundness(self) -> None:
        with self.subTest("template hypotheses are flagged and never grounded"):
            result = ReasoningAbduction().perform_reasoning("The grass is wet", {})
            self.assertFalse(result["metrics"]["grounded"])
            for hypothesis in [result["best_explanation"], *result["alternative_hypotheses"]]:
                if hypothesis:
                    self.assertNotEqual(hypothesis["origin"], "seed")
        # Template echo covered 100% of the observation, so it outranked every real candidate.
        with self.subTest("seed beats template echo"):
            context = {"seed_hypotheses": [{"hypothesis": "Memory leak in the service", "prior": 0.7, "explains": [0]}]}
            result = ReasoningAbduction().perform_reasoning("Server latency spike", context)
            self.assertEqual(result["best_explanation"]["hypothesis"], "Memory leak in the service")
            self.assertTrue(result["metrics"]["grounded"])
        with self.subTest("unrelated seed without declared link is not selected"):
            result = ReasoningAbduction().perform_reasoning(
                "Server latency spike", {"seed_hypotheses": ["Quantum tunnelling in the lobby"]}
            )
            best = result["best_explanation"]
            self.assertTrue(best is None or best["origin"] != "seed")
        with self.subTest("contradicted hypothesis is never selected"):
            context = {
                "seed_hypotheses": [{"hypothesis": "power failure", "explains": [0]}],
                "evidence_sources": [{"content": "power failure ruled out", "type": "contradiction",
                                      "confidence": 0.95, "source": "audit"}],
            }
            result = ReasoningAbduction().perform_reasoning("lights out", context)
            best = result["best_explanation"]
            self.assertTrue(best is None or best["hypothesis"] != "power failure")
            self.assertTrue(result["contradictions"])
            self.assertEqual(result["contradictions"][0]["hypothesis"], "power failure")
        with self.subTest("stopwords do not create explanations or contradictions"):
            engine = ReasoningAbduction()
            evidence = [{"content": "it is on a table", "confidence": 1.0, "source": "x", "type": "contradiction"}]
            self.assertEqual(engine._find_contradictions("what is the cause of a fault", evidence, {}), [])
            self.assertEqual(engine._explanatory_power("is a the of", evidence), 0.0)
        with self.subTest("substring overlap is not a match"):
            engine = ReasoningAbduction()
            evidence = [{"content": "wetland drainage", "confidence": 1.0, "source": "x"}]
            self.assertEqual(engine._explanatory_power("wet grass", evidence), 0.0)
        with self.subTest("index pattern is not a hypothesis source"):
            engine = ReasoningAbduction()
            engine.max_hypotheses = 20
            texts = [h["hypothesis"] for h in _all(engine.perform_reasoning(["alpha", "beta", "gamma", "delta"], {}))]
            self.assertFalse(any("Escalating" in t for t in texts))
        with self.subTest("numeric observations can yield a pattern hypothesis"):
            engine = ReasoningAbduction()
            engine.max_hypotheses = 30
            texts = [h["hypothesis"] for h in _all(engine.perform_reasoning([1, 2, 3, 5, 8], {}))]
            self.assertTrue(any("Escalating" in t for t in texts))

    def test_abduction_soundness_2(self) -> None:
        with self.subTest("instance state does not accumulate between runs"):
            engine = ReasoningAbduction()
            engine.perform_reasoning("x y", {})
            engine.perform_reasoning("z w", {})
            self.assertEqual(len(engine.evidence), 1)
        with self.subTest("rejected evidence is counted not silently dropped"):
            context = {"evidence_sources": [{"content": "weak hint", "confidence": 0.2, "source": "rumour"}]}
            result = ReasoningAbduction().perform_reasoning("x y", context)
            self.assertEqual(result["metrics"]["evidence_rejected"], 1)
        with self.subTest("empty observations are a typed error"):
            with self.assertRaises(ReasoningValidationError):
                ReasoningAbduction().perform_reasoning([], {})

    def test_malformed_optional_context_is_tolerated(self) -> None:
        for context in (None, "text", {"evidence_sources": None}, {"evidence_sources": {"a": 1}},
                        {"seed_hypotheses": None}, {"seed_hypotheses": 5}, {"known_facts": 3}, {"constraints": None}):
            ReasoningAbduction().perform_reasoning("x y", context)  # type: ignore[arg-type]


def _all(result):
    return ([result["best_explanation"]] if result["best_explanation"] else []) + result["alternative_hypotheses"]


class AnalogicalSoundnessTests(unittest.TestCase):
    SOURCE = {"name": "Computer Network", "functions": ["route packets"], "goals": ["efficiency"], "latency": 5}
    TARGET = {"name": "Urban Traffic Network", "functions": ["route vehicles"], "goals": ["efficiency"], "latency": None}

    def test_analogical_soundness(self) -> None:
        with self.subTest("select best transfer prefers a valid transfer"):
            engine = ReasoningAnalogical()
            invalid_high = {"transfer_score": 0.99, "mapping_score": 0.9, "validation": {"valid": False}}
            valid_low = {"transfer_score": 0.60, "mapping_score": 0.6, "validation": {"valid": True}}
            self.assertIs(engine.select_best_transfer([invalid_high, valid_low]), valid_low)
            self.assertIs(engine.select_best_transfer([invalid_high]), invalid_high)
            self.assertIsNone(engine.select_best_transfer([]))
        with self.subTest("cache hit does not mutate the stored result"):
            engine = ReasoningAnalogical()
            first = engine.perform_reasoning(self.TARGET, [self.SOURCE], {})
            second = engine.perform_reasoning(self.TARGET, [self.SOURCE], {})
            third = engine.perform_reasoning(self.TARGET, [self.SOURCE], {})
            self.assertFalse(first["metrics"]["cache_hit"])
            self.assertTrue(second["metrics"]["cache_hit"])
            self.assertTrue(third["metrics"]["cache_hit"])
            self.assertIsNot(second, third)
            second["best_transfer"] = "tampered"
            self.assertNotEqual(engine.perform_reasoning(self.TARGET, [self.SOURCE], {})["best_transfer"], "tampered")
        # The cache key hashed repr(...)[:1500], so inputs identical for 1500 chars collided.
        with self.subTest("large inputs sharing a prefix do not share a cache entry"):
            engine = ReasoningAnalogical()
            long_text = "x" * 2000
            target_a = {"name": "T", "notes": long_text + "A", "functions": ["route vehicles"]}
            target_b = {"name": "T", "notes": long_text + "B", "functions": ["route vehicles"]}
            engine.perform_reasoning(target_a, [self.SOURCE], {})
            second = engine.perform_reasoning(target_b, [self.SOURCE], {})
            self.assertFalse(second["metrics"]["cache_hit"])
        with self.subTest("unrelated source yields no transfer"):
            volcano = {"name": "Volcano", "functions": ["erupt lava"], "goals": ["pressure release"]}
            hospital = {"name": "Hospital", "functions": ["treat patients"], "goals": ["health"]}
            result = ReasoningAnalogical().perform_reasoning(hospital, [volcano], {})
            self.assertIsNone(result["best_transfer"])
            self.assertFalse(result["metrics"]["success"])
        with self.subTest("non mapping context is a typed error"):
            with self.assertRaises(ReasoningValidationError):
                ReasoningAnalogical().perform_reasoning(self.TARGET, [self.SOURCE], "oops")  # type: ignore[arg-type]
        with self.subTest("property similarity is memoized and stable"):
            engine = ReasoningAnalogical()
            first = engine._property_similarity("route_packets", "route packets")
            self.assertEqual(first, engine._property_similarity("route_packets", "route packets"))
            self.assertGreaterEqual(engine._property_similarity_bound("route_packets", "route packets"), first)
        with self.subTest("similarity upper bound never underestimates"):
            engine = ReasoningAnalogical()
            rng = random.Random(5)
            words = ["route", "packet", "load", "balance", "heat", "pump", "valve", "signal", "queue", "buffer"]
            for _ in range(300):
                a = "_".join(rng.sample(words, rng.randint(1, 3)))
                b = "_".join(rng.sample(words, rng.randint(1, 3)))
                self.assertGreaterEqual(engine._property_similarity_bound(a, b) + 1e-12, engine._property_similarity(a, b), (a, b))


class CauseEffectSoundnessTests(unittest.TestCase):
    EVENTS = [
        {"id": "rain", "description": "Heavy rainfall", "timestamp": 1, "attributes": {"intensity": "high", "causes": ["flood"]}},
        {"id": "river", "description": "River water level rises", "timestamp": 2, "attributes": {"intensity": "high", "effects": ["flood"]}},
        {"id": "warning", "description": "Flood warning issued", "timestamp": 3, "attributes": {"severity": "high"}},
        {"id": "evac", "description": "Residents evacuate", "timestamp": 4, "attributes": {"severity": "high"}},
    ]

    def test_cause_effect_soundness(self) -> None:
        # The recursive DFS raised RecursionError at ~1000 edges.
        with self.subTest("acyclicity check survives very long chains"):
            engine = ReasoningCauseAndEffect()
            chain = [{"source": f"n{i}", "target": f"n{i + 1}"} for i in range(6000)]
            self.assertTrue(engine._is_acyclic(chain))
            self.assertFalse(engine._is_acyclic(chain + [{"source": "n6000", "target": "n0"}]))
            self.assertFalse(engine._is_acyclic([{"source": "a", "target": "a"}]))
        with self.subTest("event count is bounded"):
            engine = ReasoningCauseAndEffect()
            engine.max_events = 10
            with self.assertRaises(ReasoningValidationError):
                engine.perform_reasoning([f"event {i}" for i in range(11)], {}, {})
        with self.subTest("counterfactual provenance is reported"):
            result = ReasoningCauseAndEffect().perform_reasoning(
                self.EVENTS, conditions={"intensity": "high"}, context={"max_time_gap": 5})
            bases = {rel["counterfactual_basis"] for rel in result["valid_relationships"]}
            self.assertTrue(bases <= {"builtin_rule", "default", "context", "simulator"})
            simulated = ReasoningCauseAndEffect().perform_reasoning(
                self.EVENTS, conditions={"intensity": "high"},
                context={"max_time_gap": 5, "counterfactual_simulator": lambda c, e, ctx: "changed"})
            self.assertIn("simulator", {r["counterfactual_basis"] for r in simulated["valid_relationships"]})
        with self.subTest("intervention is labelled as confidence scaling"):
            result = ReasoningCauseAndEffect().perform_reasoning(
                self.EVENTS, conditions={"intensity": "high"},
                context={"max_time_gap": 5, "interventions": {"rain": {"strength": 0.5}}})
            intervened = [p for p in result["predictions"] if "intervention" in p]
            self.assertTrue(intervened)
            self.assertTrue(all(p["intervention_model"] == "confidence_scaling" for p in intervened))
        with self.subTest("cache returns independent copies"):
            engine = ReasoningCauseAndEffect()
            first = engine.perform_reasoning(self.EVENTS, conditions={"intensity": "high"}, context={"max_time_gap": 5})
            second = engine.perform_reasoning(self.EVENTS, conditions={"intensity": "high"}, context={"max_time_gap": 5})
            self.assertFalse(first["metrics"]["cache_hit"])
            self.assertTrue(second["metrics"]["cache_hit"])
            second["metrics"]["success"] = "tampered"
            third = engine.perform_reasoning(self.EVENTS, conditions={"intensity": "high"}, context={"max_time_gap": 5})
            self.assertIs(third["metrics"]["success"], True)
        with self.subTest("non mapping conditions are a typed error"):
            with self.assertRaises(ReasoningValidationError):
                ReasoningCauseAndEffect().perform_reasoning(self.EVENTS, ["x"], {})  # type: ignore[arg-type]
        with self.subTest("duplicate event content does not distort distances"):
            events = [{"id": f"e{i}", "description": "same text", "timestamp": float(i)} for i in range(6)]
            engine = ReasoningCauseAndEffect()
            normalized = engine._normalize_events(events, {})
            sequential = engine._identify_sequential_relationships(normalized)
            distances = {(r.cause["id"], r.effect["id"]): r.metadata["event_distance"] for r in sequential}
            self.assertEqual(distances[("e0", "e1")], 1)
            self.assertEqual(distances[("e2", "e4")], 2)

    def test_projection_confidence_reflects_edge_strength(self) -> None:
        """Every projection was a constant 0.75 regardless of how weak the supporting edges were."""
        engine = ReasoningCauseAndEffect()

        def project(confidence):
            edges = [{"source": "a", "target": "b", "confidence": confidence},
                     {"source": "b", "target": "c", "confidence": confidence}]
            network = {"nodes": {"a": {}, "b": {}, "c": {}}, "edges": edges}
            return {(p["cause"], p["effect"]): p for p in engine._predict_with_bayesian_network(network, {})}

        strong, weak = project(0.9), project(0.3)
        self.assertGreater(strong[("a", "c")]["confidence"], weak[("a", "c")]["confidence"])
        self.assertAlmostEqual(strong[("a", "c")]["confidence"], 0.81, places=6)
        self.assertEqual(strong[("a", "c")]["path"], ["a", "b", "c"])
        self.assertLess(strong[("a", "c")]["confidence"], strong[("a", "b")]["confidence"])


class DecompositionSoundnessTests(unittest.TestCase):
    CYCLIC = {"name": "svc", "components": {
        "a": {"functions": ["alpha"], "dependencies": ["b"]},
        "b": {"functions": ["beta"], "dependencies": ["c"]},
        "c": {"functions": ["gamma"], "dependencies": ["a"]},
    }}
    ACYCLIC = {"name": "svc", "components": {
        "a": {"functions": ["alpha"], "dependencies": ["b"]},
        "b": {"functions": ["beta"], "dependencies": ["c"]},
        "c": {"functions": ["gamma"]},
    }}

    def test_decomposition_soundness(self) -> None:
        with self.subTest("circular dependencies are detected"):
            result = ReasoningDecompositional().perform_reasoning(self.CYCLIC, {})
            cycles = result["system_understanding"]["circular_dependencies"]
            self.assertEqual(len(cycles), 1)
            self.assertEqual(len(cycles[0]), 3)
            kinds = [v["type"] for v in result["system_understanding"]["vulnerabilities"]]
            self.assertIn("circular_dependency", kinds)
        with self.subTest("acyclic dependencies report no cycle"):
            result = ReasoningDecompositional().perform_reasoning(self.ACYCLIC, {})
            self.assertEqual(result["system_understanding"]["circular_dependencies"], [])
        with self.subTest("cycle finder handles self loops and long chains iteratively"):
            find = ReasoningDecompositional._find_dependency_cycles
            self.assertEqual(find([{"source": "a", "target": "a"}]), [])  # self-loops are not multi-node cycles
            chain = [{"source": f"n{i}", "target": f"n{i + 1}"} for i in range(5000)]
            self.assertEqual(find(chain), [])
            self.assertEqual(len(find(chain + [{"source": "n5000", "target": "n0"}])), 1)
        with self.subTest("excessive nesting is a typed error not recursion error"):
            root: dict = {"name": "x"}
            current = root
            for i in range(3000):
                nested = {"name": f"l{i}"}
                current["components"] = {"c": nested}
                current = nested
            with self.assertRaises(ReasoningValidationError):
                ReasoningDecompositional().perform_reasoning(root, {})
        with self.subTest("self referencing structures terminate"):
            loop: dict = {"name": "loop"}
            loop["components"] = {"self": loop}
            result = ReasoningDecompositional().perform_reasoning(loop, {})
            self.assertTrue(result["metrics"]["success"])
            cyclic_list: list = ["x"]
            cyclic_list.append(cyclic_list)
            ReasoningDecompositional().perform_reasoning({"name": "c", "items": cyclic_list}, {})
        with self.subTest("string blob is bounded and cycle safe"):
            loop: dict = {"k": "v"}
            loop["self"] = loop
            self.assertIn("v", ReasoningDecompositional._string_blob(loop))
            deep: list = []
            current = deep
            for _ in range(5000):
                nxt: list = []
                current.append(nxt)
                current = nxt
            ReasoningDecompositional._string_blob(deep)
        with self.subTest("free text is flagged as not decomposed"):
            result = ReasoningDecompositional().perform_reasoning("plan the migration", {})
            self.assertFalse(result["metrics"]["decomposed"])
        with self.subTest("cached report is a private copy"):
            engine = ReasoningDecompositional()
            first = engine.perform_reasoning(self.ACYCLIC, {})
            first["metrics"]["total_components"] = -1
            second = engine.perform_reasoning(self.ACYCLIC, {})
            self.assertGreater(second["metrics"]["total_components"], 0)

    def test_large_inputs_sharing_a_prefix_do_not_share_a_cache_entry(self) -> None:
        """The cache key hashed a truncated repr, so inputs equal for the first 1500+ chars collided."""
        engine = ReasoningDecompositional()
        padding = "p" * 2500

        def system(tag):
            return {"name": "s", "components": {
                "a": {"functions": ["f"], "note": padding + tag}, "b": {"functions": ["g"]}}}

        engine.perform_reasoning(system("1"), {})
        second = engine.perform_reasoning(system("2"), {})
        self.assertTrue(second["decomposition_tree"]["content"]["components"]["a"]["note"].endswith("2"))


if __name__ == "__main__":
    unittest.main()
