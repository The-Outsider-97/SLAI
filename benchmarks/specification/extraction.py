"""Requirement extraction on unseen short briefs, against what SLAI could already do.

    python -m benchmarks.specification.extraction

Three rounds of sentences, written and labelled by the author of the subsystem before their first run and not changed after it:

* ``ROUND_1`` led to corrections (the month May, "after at least", German "hat ... zu"). It is therefore development data now;
  its first run gave precision 0.941 and recall 0.970 for rules and 3 of 4 conflicts.
* ``ROUND_2`` led to corrections too ("nobody may" read as a permission, "is not required", "is to be", units counted as shared
  words). First run: precision 0.960, recall 0.750, one false conflict in 8 pairs.
* ``ROUND_3`` was written after those corrections. Its FIRST RUN is the result to quote: precision 1.000 (0.867 to 1.000), recall
  0.781 (0.612 to 0.890), the right kind for 25 of 25 found rules, 2 of 4 conflicts and none invented; the keyword rule
  reached precision 1.000 and recall 0.594. One missed conflict exposed a defect that was corrected afterwards ("8 °C." did not end a
  sentence), so the program now prints 3 of 4. The missed rules were left as they are.

Neither is reviewed by an independent requirements engineer, so the numbers show behaviour on clean, invented sentences and
say nothing about real documents. Systems compared on the same sentences:

* ``specification``  SpecificationEngine.extract_requirements
* ``language``       the Language agent's NLU frame; a sentence counts when its modality is something other than declarative
* ``keyword``        any obligation word of the four languages; the simplest thing that could work

Reported per system: precision, recall and F1 of "this sentence states a rule", with a 95% Wilson interval for precision and
recall. For Specification also: the kind of rule, exactness of the source anchors, vague wording and conflicts found, latency.
"""
from __future__ import annotations

__version__ = "2.5.0"

import json
import math
import re

from statistics import median, quantiles
from time import perf_counter
from typing import Any

R, P, M, E, S, N = "requirement", "prohibition", "permission", "exemption", "suggestion", None
#: (language, sentence, kind of rule or None, contains vague wording)
ROUND_1: tuple[tuple[str, str, Any, bool], ...] = (
    ("en", "The booking service shall confirm a reservation within 5 seconds.", R, False), ("en", "The hotel has 42 rooms on three floors.", N, False),
    ("en", "Guests must not enter the engine room.", P, False), ("en", "A guest may cancel a booking until 24 hours before arrival.", M, False),
    ("en", "The night porter should check the rear door.", S, False), ("en", "Payments must be handled quickly.", R, True),
    ("en", "Members need not show a card.", E, False), ("en", "In May the garden is full of roses.", N, False),
    ("en", "The manager must have forgotten the keys last week.", N, False), ("en", "The kitchen is required to log the fridge temperature every 4 hours.", R, False),
    ("en", "If the alarm sounds, the lift shall return to the ground floor.", R, False), ("en", "The website should be user-friendly.", S, True),
    ("en", "Nobody complained about the breakfast.", N, False), ("en", "Staff are not allowed to accept cash.", P, False),
    ("en", "The invoice shall list each night separately.", R, False), ("en", "The old system used paper cards.", N, False),
    ("nl", "De pomp moet binnen 10 seconden stoppen.", R, False), ("nl", "De tuin ligt aan de rivier.", N, False),
    ("nl", "Bezoekers mogen de machinekamer niet betreden.", P, False), ("nl", "Leden mogen gratis parkeren.", M, False),
    ("nl", "De receptie dient elke melding vast te leggen.", R, False), ("nl", "Het gebouw is in 1931 geopend.", N, False),
    ("nl", "De website moet snel laden.", R, True), ("nl", "Een pasje is niet verplicht.", E, False),
    ("nl", "De brandweer kwam gisteren langs.", N, False), ("nl", "De beheerder hoeft de sleutel niet te tonen.", E, False),
    ("nl", "Het is verboden te roken in de hal.", P, False), ("nl", "De lift moet minstens 8 personen kunnen dragen.", R, False),
    ("de", "Die Anlage muss innerhalb von 5 Sekunden abschalten.", R, False), ("de", "Das Haus hat drei Etagen.", N, False),
    ("de", "Besucher dürfen den Maschinenraum nicht betreten.", P, False), ("de", "Mitglieder dürfen kostenlos parken.", M, False),
    ("de", "Der Bericht soll jeden Montag erscheinen.", S, False), ("de", "Gestern kam die Feuerwehr.", N, False),
    ("de", "Das System hat jede Anfrage zu protokollieren.", R, False), ("de", "Der Garten liegt am Fluss.", N, False),
    ("fr", "La pompe doit s'arrêter en 5 secondes.", R, False), ("fr", "Le jardin se trouve près de la rivière.", N, False),
    ("fr", "Les visiteurs ne doivent pas entrer dans la salle des machines.", P, False), ("fr", "Les membres peuvent se garer gratuitement.", M, False),
    ("fr", "Il est interdit de fumer dans le hall.", P, False), ("fr", "L'hôtel a ouvert en 1931.", N, False),
    ("es", "La bomba debe detenerse en 5 segundos.", R, False), ("es", "El jardín está junto al río.", N, False),
    ("es", "Los visitantes no deben entrar en la sala de máquinas.", P, False), ("es", "Los socios pueden aparcar gratis.", M, False),
    ("es", "Está prohibido fumar en el vestíbulo.", P, False), ("es", "El hotel abrió en 1931.", N, False),
)
#: pairs of sentences; the second value says whether both can hold together
PAIRS_1 = (("The door shall close within 5 s.", "The door shall close within 9 s.", False), ("The door shall close within 5 s.", "The door shall close after at least 9 s.", True),
         ("Guests may use the pool.", "Guests must not use the pool.", True), ("The lamp shall be on at night.", "The lamp shall be blue.", False),
         ("The report must contain at least 10 pages.", "The report must contain at most 5 pages.", True), ("The report must contain at least 5 pages.", "The report must contain at most 10 pages.", False),
         ("The system shall store the address of the guest.", "The system shall not store the address of the guest.", True), ("The heater shall start before 7 h.", "The pump shall start after 9 h.", False))
ROUND_2: tuple[tuple[str, str, Any, bool], ...] = (
    ("en", "Each parcel shall carry a printed label.", R, False), ("en", "Drivers work in three shifts.", N, False), ("en", "The depot must not store lithium batteries.", P, False),
    ("en", "Customers may track a parcel online.", M, False), ("en", "The dashboard shall give a sufficient overview.", R, True), ("en", "It must be raining outside.", N, False),
    ("en", "No driver may use a phone while driving.", P, False), ("en", "The scanner has to beep after every scan.", R, False), ("en", "A signature is not required for letters.", E, False),
    ("en", "The van was repaired in March.", N, False), ("en", "When a parcel is lost, the depot shall inform the sender within 2 days.", R, False), ("en", "The label should include a barcode.", S, False),
    ("en", "Sorting takes about four hours.", N, False), ("en", "Employees are entitled to a break of 30 minutes.", M, False), ("en", "The archive is to be kept for 7 years.", R, False), ("en", "The gate will open at 6.", R, False),
    ("nl", "Chauffeurs moeten hun rijbewijs tonen.", R, False), ("nl", "Het magazijn staat in Rotterdam.", N, False), ("nl", "Pakketten zwaarder dan 30 kg worden niet geaccepteerd.", P, False), ("nl", "De klant kan het pakket online volgen.", M, False),
    ("nl", "Het scherm moet een duidelijk overzicht geven.", R, True), ("nl", "Niemand mag het alarm uitschakelen.", P, False), ("nl", "De weg was gisteren afgesloten.", N, False), ("nl", "Het etiket is verplicht.", R, False),
    ("de", "Jedes Paket muss ein Etikett tragen.", R, False), ("de", "Das Lager steht in Hamburg.", N, False), ("de", "Fahrer dürfen kein Telefon benutzen.", P, False), ("de", "Eine Unterschrift ist nicht erforderlich.", E, False),
    ("de", "Der Bericht ist jeden Monat zu erstellen.", R, False), ("de", "Kunden können das Paket verfolgen.", M, False), ("de", "Der Wagen wurde im März repariert.", N, False), ("de", "Die Anzeige muss schnell reagieren.", R, True),
    ("fr", "Chaque colis doit porter une étiquette.", R, False), ("fr", "L'entrepôt se trouve à Lyon.", N, False), ("fr", "Le chauffeur ne peut pas utiliser un téléphone.", P, False), ("fr", "Le client peut suivre son colis.", M, False),
    ("fr", "Le rapport devrait paraître chaque mois.", S, False), ("fr", "La camionnette a été réparée en mars.", N, False),
    ("es", "Cada paquete debe llevar una etiqueta.", R, False), ("es", "El almacén está en Sevilla.", N, False), ("es", "El conductor no puede usar el teléfono.", P, False), ("es", "El cliente puede seguir su paquete.", M, False),
    ("es", "El informe debería salir cada mes.", S, False), ("es", "La furgoneta fue reparada en marzo.", N, False),
)
PAIRS_2 = (("The archive shall keep a letter for at least 7 years.", "The archive shall keep a letter for at most 5 years.", True), ("The scanner shall read a label within 1 s.", "The scanner shall read a label within 1 minute.", False),
           ("Drivers may carry passengers.", "Drivers must not carry passengers.", True), ("The van must be white.", "The van must be washed every week.", False),
           ("The parcel shall weigh less than 30 kg.", "The parcel shall weigh more than 40000 g.", True), ("The gate shall open at 6 h.", "The gate shall close at 20 h.", False),
           ("Customers need not sign for a letter.", "Customers must sign for a letter.", True), ("The depot shall store the parcel for 14 days.", "The depot shall store the letter for 30 days.", False))
ROUND_3: tuple[tuple[str, str, Any, bool], ...] = (
    ("en", "The clinic shall keep vaccines below 8 °C.", R, False), ("en", "The clinic moved to a new building last year.", N, False), ("en", "Nurses must not share an account.", P, False), ("en", "A patient may bring one visitor.", M, False),
    ("en", "Every fridge must have a thermometer.", R, False), ("en", "The waiting room was painted green.", N, False), ("en", "It is forbidden to eat in the laboratory.", P, False), ("en", "Visitors do not have to register.", E, False),
    ("en", "The alarm must be reasonably loud.", R, True), ("en", "Under no circumstances may a sample leave the building.", P, False), ("en", "The doctor is responsible for the final report.", R, False), ("en", "Samples should be tested on the same day.", S, False),
    ("en", "Unless the patient objects, the clinic shall send a letter.", R, False), ("en", "Most patients arrive before noon.", N, False), ("en", "The list needs to be updated weekly.", R, False), ("en", "The nurse had to leave early yesterday.", N, False),
    ("nl", "De koelkast mag niet warmer worden dan 8 graden.", P, False), ("nl", "De kliniek is vorig jaar verhuisd.", N, False), ("nl", "Elke patiënt krijgt binnen 2 dagen een brief.", R, False), ("nl", "Bezoekers hoeven zich niet te melden.", E, False),
    ("nl", "De arts moet het verslag ondertekenen.", R, False), ("nl", "Eten is in het laboratorium niet toegestaan.", P, False), ("nl", "De verpleegkundige kwam te laat.", N, False), ("nl", "Een patiënt mag één bezoeker meenemen.", M, False),
    ("de", "Der Arzt muss den Bericht unterschreiben.", R, False), ("de", "Die Klinik ist letztes Jahr umgezogen.", N, False), ("de", "Proben dürfen das Gebäude nicht verlassen.", P, False), ("de", "Besucher müssen sich nicht anmelden.", E, False),
    ("de", "Essen ist im Labor verboten.", P, False), ("de", "Ein Patient darf einen Besucher mitbringen.", M, False), ("de", "Der Alarm muss ausreichend laut sein.", R, True), ("de", "Die Wand ist grün.", N, False),
    ("fr", "Le médecin doit signer le rapport.", R, False), ("fr", "La clinique a déménagé l'an dernier.", N, False), ("fr", "Il est interdit de manger dans le laboratoire.", P, False), ("fr", "Un patient peut amener un visiteur.", M, False),
    ("fr", "Les visiteurs ne sont pas obligés de s'inscrire.", E, False), ("fr", "Le mur est vert.", N, False),
    ("es", "El médico debe firmar el informe.", R, False), ("es", "La clínica se mudó el año pasado.", N, False), ("es", "No se puede comer en el laboratorio.", P, False), ("es", "Un paciente puede traer un visitante.", M, False),
    ("es", "Los visitantes no tienen que registrarse.", E, False), ("es", "La pared es verde.", N, False),
)
PAIRS_3 = (("The fridge shall stay below 8 °C.", "The fridge shall stay above 10 °C.", True), ("The fridge shall stay below 8 °C.", "The freezer shall stay below -18 °C.", False),
           ("Visitors must register at the desk.", "Visitors need not register at the desk.", True), ("The nurse must label the sample.", "The doctor must label the report.", False),
           ("Nobody may open the cabinet.", "The pharmacist may open the cabinet.", True), ("The clinic shall send the letter within 2 days.", "The clinic shall send the letter within 48 h.", False),
           ("The record must be kept for at least 10 years.", "The record must be kept for no more than 5 years.", True), ("The lamp must be tested monthly.", "The lamp must be cleaned weekly.", False))
KEYWORDS = re.compile(r"\b(shall|must|should|may|need not|required|not allowed|moet|moeten|mag|mogen|dient|verboden|verplicht|hoeft|muss|müssen|darf|dürfen|soll|doit|doivent|peuvent|interdit|debe|deben|pueden|prohibido)\b", re.I)


def wilson(hits: int, n: int) -> list[float]:
    if not n:
        return [0.0, 1.0]
    z, p = 1.959964, hits / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(mid - half, 3), round(mid + half, 3)]


def rates(found: list[bool], truth: list[bool]) -> dict[str, Any]:
    tp = sum(a and b for a, b in zip(found, truth))
    precision, recall = tp / max(1, sum(found)), tp / max(1, sum(truth))
    return {"precision": round(precision, 3), "precision_95": wilson(tp, sum(found)), "recall": round(recall, 3), "recall_95": wilson(tp, sum(truth)),
            "f1": round(2 * precision * recall / (precision + recall), 3) if tp else 0.0, "found": sum(found), "true": sum(truth)}


def analysed(engine: Any, text: str, language: str) -> set[str]:
    """Codes of the findings of a full analysis; a text without any rule has none."""
    if not any(r["kind"] != "fact" for r in engine.extract_requirements({"documents": [{"document_id": "d", "text": text, "language": language}]})["requirements"]):
        return set()
    base = {"tenant_id": "bench", "project_id": "b"}
    made = engine.create_draft({**base, "title": "text", "documents": [{"document_id": "d", "text": text, "language": language}]})
    out = engine.analyze_specification({**base, "spec_id": made["spec_id"]})
    engine.delete_specification({**base, "spec_id": made["spec_id"], "expected_revision": 1})
    return {f["code"] for f in out["findings"]}


def specification(sentences: Any, pairs: Any) -> tuple[list[Any], dict[str, Any]]:
    from src.agents.specification.specification_engine import SpecificationEngine

    engine, kinds, times, exact, anchors, vague = SpecificationEngine(), [], [], 0, 0, []
    for language, sentence, _, _ in sentences:
        started = perf_counter()
        out = engine.extract_requirements({"documents": [{"document_id": "d", "text": sentence, "language": language}]})
        times.append((perf_counter() - started) * 1000)
        rules = [r for r in out["requirements"] if r["kind"] != "fact"]
        kinds.append(rules[0]["kind"] if rules else None)
        for r in rules:
            for a in r["sources"]:
                anchors, exact = anchors + 1, exact + (sentence[a["start"]:a["end"]] == a["quote"])
        vague.append("vague_term" in analysed(engine, sentence, language))
    rule = [k is not None for _, _, k, _ in sentences]
    both = [(k, t) for k, (_, _, t, _) in zip(kinds, sentences) if k is not None and t is not None]
    conflicts = []
    for a, b, _ in pairs:
        conflicts.append(bool({"contradiction", "conflicting_measures", "constraint_conflict"} & analysed(engine, f"{a}\n{b}", "en")))
    cuts = quantiles(times, n=20)
    return kinds, {"rule": rates([k is not None for k in kinds], rule), "kind_correct": f"{sum(a == b for a, b in both)} of {len(both)}", "exact_anchors": f"{exact} of {anchors}",
                   "vague_wording": rates(vague, [v for *_, v in sentences]), "wrong_pairs": [a for (a, _, c), found in zip(pairs, conflicts) if c != found], "conflicts": rates(conflicts, [c for *_, c in pairs]), "ms_per_sentence": {"p50": round(median(times), 2), "p95": round(cuts[18], 2)}}


def language(sentences: Any) -> dict[str, Any]:
    from src.agents.agent_factory import AgentFactory
    from src.agents.collaborative.shared_memory import SharedMemory

    factory = AgentFactory()
    try:
        nlu = factory.create("language", SharedMemory()).nlu_engine
        found = [str(nlu.parse(sentence).modality).lower() not in ("declarative", "none", "") for _, sentence, _, _ in sentences]
    finally:
        factory.shutdown()
    return {"rule": rates(found, [k is not None for _, _, k, _ in sentences])}


def measure(sentences: Any, pairs: Any) -> dict[str, Any]:
    kinds, result = specification(sentences, pairs)
    truth = [k is not None for _, _, k, _ in sentences]
    return {"sentences": len(sentences), "specification": result, "keyword": {"rule": rates([bool(KEYWORDS.search(s)) for _, s, _, _ in sentences], truth)}, "language": language(sentences),
            "errors": [{"text": s, "expected": t, "found": k} for k, (_, s, t, _) in zip(kinds, sentences) if k != t]}


def main() -> dict[str, Any]:
    return {"annotation": "author only, not independently reviewed", "round_1_development": measure(ROUND_1, PAIRS_1), "round_2_development": measure(ROUND_2, PAIRS_2), "round_3": measure(ROUND_3, PAIRS_3)}


if __name__ == "__main__":
    print("RESULT " + json.dumps(main(), ensure_ascii=False, indent=1))
