"""Shared normative-text reader and request validation: offsets, negation, exceptions, numbers and refusals."""
from __future__ import annotations

import pytest

from src.agents.base.utils.request_validation import RequestValidator, digest, parse_settings, safe_error_context
from src.agents.specification.utils.specification_errors import SpecificationValidationError
from src.utils import normative_text as nt

TEXT = """# Heading
The pump must be 12 m. Then stop, e.g. at night. See Art. 5(1) of the Act.

The system shall:
- write 1,000 rows per second or more
- store files up to 20 MB
New line at the margin."""


def test_every_segment_is_an_exact_slice_of_the_source():
    segments = nt.segment(TEXT)
    assert all(TEXT[s.start:s.end] == s.text for s in segments)
    assert [s.kind for s in segments] == ["heading", "sentence", "sentence", "sentence", "sentence", "item", "item", "sentence"]
    assert segments[1].text == "The pump must be 12 m."
    assert [s.lead for s in segments if s.kind == "item"] == [4, 4]


@pytest.mark.parametrize("text, lang, modality", [
    ("Users shall not delete records.", "en", "prohibited"), ("The buyer shall not be required to pay.", "en", "exempt"), ("No employee may share passwords.", "en", "prohibited"),
    ("The buyer may cancel.", "en", "permitted"), ("Het systeem mag de gegevens niet bewaren.", "nl", "prohibited"), ("De koper hoeft niet te betalen.", "nl", "exempt"),
    ("Der Nutzer muss nicht zahlen.", "de", "exempt"), ("Der Nutzer darf die Daten nicht löschen.", "de", "prohibited"), ("Le client ne doit pas payer.", "fr", "prohibited"),
    ("El cliente no debe pagar.", "es", "prohibited"), ("El cliente deberá pagar.", "es", "mandatory"),
])
def test_negation_decides_the_modality(text, lang, modality):
    assert nt.modals(text, lang)[0].modality == modality


@pytest.mark.parametrize("text, relation", [
    ("Latency must not exceed 5 s.", "le"), ("Latency shall not be longer than 5 s.", "le"), ("It shall be no longer than 5 s.", "le"), ("The load must not be below 3 kg.", "ge"),
    ("Het systeem mag de gegevens niet langer dan 30 dagen bewaren.", "le"), ("It must hold at least 5 kg.", "ge"), ("It must take 5 s or less.", "le"),
])
def test_a_bound_survives_double_negation(text, relation):
    lang = nt.detect_language(text) or "en"
    assert nt.required_relation(nt.quantities(text)[0], nt.modals(text, lang)[0].modality) == relation


@pytest.mark.parametrize("raw, value", [("1,000.5", 1000.5), ("1.000,5", 1000.5), ("2,5", 2.5), ("2.5", 2.5), ("1.000", 1000.0), ("0.125", 0.125)])
def test_numbers_in_both_notations(raw, value):
    assert nt.parse_number(raw) == value


def test_references_dates_and_standards_are_not_quantities():
    assert nt.quantities("See section 4.2 of ISO 9001, dated 1 March 2027, article 5(1).") == []
    q = nt.quantities("The wall must be 5 mm ± 0.5 mm.")[0]
    assert (q.value, q.unit, q.tolerance) == (5.0, "mm", 0.5)


def test_language_and_conditions_abstain_instead_of_guessing():
    assert nt.detect_language("PostgreSQL 14") is None
    assert nt.undelimited_condition("While in maintenance the pump must be off.", "en") == "state"
    assert [c.kind for c in nt.conditions("Users must pay unless the invoice is disputed.", "en")] == ["exception"]


def test_validation_names_the_field_and_never_the_value():
    check = RequestValidator(SpecificationValidationError)
    with pytest.raises(SpecificationValidationError) as error:
        check.fields({"secret text": 1}, ("id",))
    assert "secret text" not in str(error.value)
    for bad in (True, float("nan"), "1", 11):
        with pytest.raises(SpecificationValidationError):
            check.number(bad, 0, 10, "x")
    with pytest.raises(SpecificationValidationError):
        parse_settings({"a": 1, "b": 2}, {"a": ("int", 0, 5)}, check)
    assert safe_error_context({"token": "x", "field": "a", "rows": [1]}, {"token"}) == {"field": "a", "rows": "list"}
    assert digest({"b": 1, "a": 2}) == digest({"a": 2, "b": 1})


@pytest.mark.parametrize("language, text, modality", [
    ("en", "In May the garden is full of roses.", None), ("en", "The shop closes on 1 May 2027.", None), ("en", "The guest may leave.", "permitted"), ("en", "May the tenant sublet, the landlord is told.", "permitted"),
    ("de", "Das System hat jede Anfrage zu protokollieren.", "mandatory"), ("de", "Das Haus hat einen Zugang zu Gärten.", None),
])
def test_words_that_only_look_like_modals(language, text, modality):
    found = nt.modals(text, language)
    assert (found[0].modality if found else None) == modality


def test_after_with_a_bound_is_a_value_not_an_event():
    assert not list(nt.conditions("The door shall close after at least 9 s.", "en"))
    assert [c.kind for c in nt.conditions("The door shall close after the last guest leaves.", "en")] == ["event"]


@pytest.mark.parametrize("language, text, modality", [
    ("en", "Nobody may disable the alarm.", "prohibited"), ("en", "No one shall enter.", "prohibited"), ("en", "The seal is not to be broken.", "prohibited"), ("nl", "Niemand mag het alarm uitschakelen.", "prohibited"),
    ("nl", "Zonder pas mag niemand naar binnen.", "prohibited"), ("de", "Niemand darf den Alarm abschalten.", "prohibited"), ("de", "Kein Fahrer darf rauchen.", "prohibited"), ("fr", "Personne ne peut entrer.", "prohibited"),
    ("fr", "Aucun chauffeur ne peut fumer.", "prohibited"), ("es", "Nadie puede entrar.", "prohibited"), ("es", "Ningún conductor puede fumar.", "prohibited"),
    ("en", "A signature is not required.", "exempt"), ("nl", "Een handtekening is niet nodig.", "exempt"), ("de", "Eine Unterschrift ist nicht erforderlich.", "exempt"),
])
def test_a_negated_subject_or_predicate_never_reads_as_a_permission_or_duty(language, text, modality):
    assert nt.modals(text, language)[0].modality == modality
