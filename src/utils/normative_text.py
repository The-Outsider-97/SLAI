"""Structure of normative text (requirements, statutes, contracts) with exact source offsets.

Rule based and deterministic: it finds sentences, modal wording, conditions, exceptions and quantities by listed cue words in
English, Dutch, German, French and Spanish.  It reads wording, it does not understand it; callers treat the output as
candidates.  Every result carries offsets into the *unchanged* input, because an anchor into normalised text cannot be
checked against the source document.  (The Language agent's segmentation collapses whitespace first, so it cannot provide
such anchors.)  An undetermined language is reported as ``None``, never guessed.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

LANGUAGES = ("en", "nl", "de", "fr", "es")

# --------------------------------------------------------------------------- vocabulary
_FUNCTION_WORDS = {
    "en": "the of and to in is that for with be by on are this shall must not or an as from if when at which it within",
    "nl": "de het een en van in is dat voor met te niet op zijn door aan als bij worden moet dient binnen naar wordt die deze of",
    "de": "der die das und von zu ist den mit für nicht auf ein eine wird werden dem des im bei muss innerhalb oder sind",
    "fr": "le la les de des du et est un une pour dans par sur ne pas que qui doit au aux avec être ou sont",
    "es": "el la los las de del y es un una para en por con no que se debe al su ser o son lo",
}
_STOP = {k: frozenset(v.split()) for k, v in _FUNCTION_WORDS.items()}
_EXTRA_STOP = {
    "en": "a its their his her they them will should may can cannot has have had do does all any each every no than then such these those was were been being so also into per",
    "nl": "alle elke geen dan zo ook per hun haar uit over tot om er zich moeten dienen mag mogen kan kunnen zal zullen",
    "de": "alle jede jeder kein keine als so auch pro ihr ihre aus über bis um sich müssen darf dürfen kann können soll sollen",
    "fr": "tout toute tous chaque aucun aucune plus si aussi leur leurs sa son ses il elle doivent peut peuvent ce cette",
    "es": "todo toda todos cada ningún ninguna más si también sus deben puede pueden este esta",
}
STOPWORDS = {k: _STOP[k] | frozenset(_EXTRA_STOP[k].split()) for k in LANGUAGES}

#: (modality, pattern); the first match by priority order wins at equal start, otherwise the earliest in the text.
_G = r"(?:\s+[\w'’\-]+){0,6}?\s+"          # up to six words between the parts of a split negation
# "may" as a verb: not the month in "in May", "until May" or "1 May 2027"
_MAY = r"(?<!\bin\s)(?<!\bof\s)(?<!\bby\s)(?<!\buntil\s)(?<!\bsince\s)(?<!\bbefore\s)(?<!\d\s)\bmay\b(?!\s+\d)"
_MODALS: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (
        ("exempt", r"\b(?:need|needs)\s+not\b|\bshall\s+not\s+be\s+(?:required|obliged|obligated)\s+to\b|\b(?:is|are|be)\s+under\s+no\s+obligation\s+to\b|\b(?:is|are)\s+not\s+(?:required|obliged|obligated|mandatory|necessary)\b|\b(?:do|does)\s+not\s+(?:have|need)\s+to\b"),
        ("prohibited", r"\b(?:shall|must|may|can|will)\s+(?:not|never|in\s+no\s+event)\b|\bcannot\b|\bmustn't\b|\b(?:is|are)\s+(?:prohibited|forbidden|not\s+(?:allowed|permitted|entitled))\b|\bno\s+[\w\- ]{1,60}?\s(?:shall|may|must|can)\b|\bneither\s+[\w\- ]{1,60}?\s(?:shall|may|must)\b|\b(?:nobody|no\s+one)\s+(?:shall|may|must|can)\b|\b(?:is|are)\s+not\s+to\s+be\b"),
        ("recommended", r"\bshould(?:\s+not)?\b|\b(?:is|are)\s+(?:recommended|advised)\b|\bought\s+to\b"),
        ("mandatory", r"\bshall\b|\bmust\b|\b(?:is|are)\s+(?:required|obliged|obligated)\s+to\b|\b(?:has|have)\s+to\b|\b(?:is|are)\s+mandatory\b|\b(?:undertakes|agrees)\s+to\b|\b(?:is|are)\s+to\s+be\s+\w+(?:ed|en|pt|ld|nt|de)\b"),
        ("permitted", _MAY + r"|\b(?:is|are)\s+(?:entitled|permitted|allowed)\s+to\b|\bhas\s+the\s+right\s+to\b|\bhave\s+the\s+right\s+to\b|\boptionally\b"),
        ("ability", r"\bcan\b|\b(?:is|are)\s+able\s+to\b"),
        ("declared", r"\bwill\b"),
    ),
    "nl": (
        ("exempt", rf"\bhoe(?:ft|ven){_G}?(?:niet|geen)\b|\b(?:is|zijn)\s+niet\s+(?:verplicht|vereist|nodig|noodzakelijk)\b"),
        ("prohibited", rf"\b(?:mag|mogen|kan|kunnen|moet|moeten|dient|dienen|zal|zullen)(?:{_G}|\s+)(?:niet|geen|nooit)\b|\b(?:is|zijn)\s+(?:verboden|niet\s+toegestaan)\b|\bgeen\s+[\w\- ]{{1,40}}?\s(?:mag|mogen)\b|\bniemand\s+(?:mag|kan|zal)\b|\b(?:mag|kan|zal)\s+niemand\b|\bword(?:t|en)\s+niet\s+(?:geaccepteerd|toegelaten|toegestaan)\b"),
        ("recommended", r"\bzou(?:den)?\s+moeten\b|\bbij\s+voorkeur\b|\bwordt\s+aanbevolen\b"),
        ("mandatory", r"\bmoet(?:en)?\b|\bdien(?:t|en)\b|\b(?:is|zijn)\s+verplicht\b|\bverplicht\s+zich\b"),
        ("permitted", r"\bmag\b|\bmogen\b|\b(?:is|zijn)\s+(?:toegestaan|bevoegd|gerechtigd)\b|\bheeft\s+het\s+recht\b"),
        ("ability", r"\bkan\b|\bkunnen\b"),
        ("declared", r"\bzal\b|\bzullen\b"),
    ),
    "de": (
        ("exempt", rf"\b(?:muss|müssen)(?:{_G}|\s+)(?:nicht|kein\w*)\b|\b(?:ist|sind)\s+nicht\s+(?:verpflichtet|erforderlich|nötig|notwendig)\b"),
        ("prohibited", rf"\b(?:darf|dürfen|kann|können)(?:{_G}|\s+)(?:nicht|kein\w*|nie(?:mals)?)\b|\b(?:ist|sind)\s+(?:verboten|untersagt|nicht\s+(?:erlaubt|zulässig))\b|\b(?:niemand|keiner|kein(?:e|en|er|es)?\s+[\w\- ]{{1,40}}?)\s+(?:darf|dürfen|kann|können)\b|\b(?:darf|kann)\s+(?:niemand|keiner)\b"),
        ("recommended", r"\bsoll(?:te|ten|en)?\b|\bwird\s+empfohlen\b"),
        ("mandatory", r"\bmuss\b|\bmüssen\b|\b(?:ist|sind)\s+verpflichtet\b|\bverpflichtet\s+sich\b|\b(?:hat|haben|ist|sind)\b(?:\s+(?!(?:nicht|leicht|schwer|einfach|kaum)\b)[\w\-]+){0,8}?\s+zu\s+(?-i:[a-zäöüß]+e?n)(?=\s*(?:[.,;:]|$))"),
        ("permitted", r"\bdarf\b|\bdürfen\b|\b(?:ist|sind)\s+(?:berechtigt|erlaubt|zulässig)\b"),
        ("ability", r"\bkann\b|\bkönnen\b"),
        ("declared", r"\bwird\b|\bwerden\b"),
    ),
    "fr": (
        ("exempt", r"\bn['’]est\s+pas\s+(?:tenue?|obligée?)\b|\bn['’]a\s+pas\s+à\b"),
        ("prohibited", rf"\bne\s+(?:doit|doivent|peut|peuvent)(?:{_G}|\s+)(?:pas|jamais|aucune?)\b|\best\s+interdite?\b|\bsont\s+interdit(?:e?s)\b|\b(?:personne|nul|aucune?\s+[\w\-]+)\s+ne\s+(?:doit|doivent|peut|peuvent)\b"),
        ("recommended", r"\bdevrai(?:t|ent)\b|\best\s+recommandée?\b"),
        ("mandatory", r"\bdoi(?:t|vent)\b|\best\s+(?:tenue?|obligée?)\b|\bs['’]engage\s+à\b"),
        ("permitted", r"\ba\s+le\s+droit\b|\best\s+autorisée?\b|\bpeu(?:t|vent)\b"),
        ("declared", r"\bsera\b|\bseront\b"),
    ),
    "es": (
        ("exempt", r"\bno\s+(?:está|están)\s+obligad[oa]s?\b|\bno\s+es\s+necesario\b|\bno\s+tiene\s+que\b"),
        ("prohibited", r"\bno\s+(?:se\s+)?(?:debe|deben|deberá|deberán|puede|pueden|podrá|podrán)\b|\b(?:está|queda)\s+prohibid[oa]\b|\bprohibid[oa]s?\b|\b(?:nadie|ning[uú]n[oa]?\s+[\w\-]+)\s+(?:debe|deberá|puede|podrá)\b"),
        ("recommended", r"\bdeberían?\b|\bse\s+recomienda\b"),
        ("mandatory", r"\bdeben?\b|\bdeberán?\b|\bestá\s+obligad[oa]\b|\btiene\s+que\b|\bse\s+obliga\s+a\b"),
        ("permitted", r"\bpuede[n]?\b|\bpodrán?\b|\btiene\s+derecho\b"),
        ("declared", r"\bserán?\b"),
    ),
}
MODALITIES = ("mandatory", "prohibited", "recommended", "permitted", "exempt", "ability", "declared")

_CONDITIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (("exception", r"unless|except(?:\s+(?:that|where|when|if|for|in))?|other\s+than|with\s+the\s+exception\s+of|save\s+(?:that|where|as)"),
           ("override", r"notwithstanding|in\s+derogation\s+of"),
           ("proviso", r"provided\s+that|subject\s+to|on\s+condition\s+that|only\s+if"),
           ("event", r"when(?:ever)?|once|upon|as\s+soon\s+as|after(?!\s+at\s+(?:least|most)\b)"),
           ("state", r"while|as\s+long\s+as|during"), ("option", r"where"), ("if", r"if|in\s+case|in\s+the\s+event\s+(?:that|of)")),
    "nl": (("exception", r"tenzij|behalve|met\s+uitzondering\s+van|uitgezonderd|behoudens"), ("override", r"in\s+afwijking\s+van|niettegenstaande"),
           ("proviso", r"mits|op\s+voorwaarde\s+dat|onder\s+voorbehoud\s+van"), ("event", r"wanneer|zodra|nadat|na(?!\s+(?:minstens|ten\s*minste|minimaal|hoogstens)\b)"),
           ("state", r"terwijl|zolang|tijdens|gedurende"), ("option", r"waar"), ("if", r"indien|als|ingeval")),
    "de": (("exception", r"es\s+sei\s+denn|außer|ausgenommen|mit\s+ausnahme\s+von"), ("override", r"ungeachtet|abweichend\s+von"),
           ("proviso", r"sofern|vorausgesetzt,?\s+dass|vorbehaltlich"), ("event", r"sobald|nachdem|nach(?!\s+(?:mindestens|höchstens)\b)"),
           ("state", r"während|solange"), ("option", r"soweit"), ("if", r"wenn|falls")),
    "fr": (("exception", r"sauf(?:\s+si)?|à\s+moins\s+que|excepté|à\s+l['’]exception\s+de"), ("override", r"nonobstant|par\s+dérogation\s+à"),
           ("proviso", r"à\s+condition\s+que|sous\s+réserve\s+de"), ("event", r"lorsque?|quand|dès\s+que|après"),
           ("state", r"pendant|tant\s+que|durant"), ("option", r"là\s+où"), ("if", r"si|en\s+cas\s+de")),
    "es": (("exception", r"salvo(?:\s+que)?|excepto|a\s+menos\s+que|con\s+excepción\s+de"), ("override", r"no\s+obstante|sin\s+perjuicio\s+de"),
           ("proviso", r"siempre\s+que|a\s+condición\s+de\s+que|sujeto\s+a"), ("event", r"cuando|tan\s+pronto\s+como|después\s+de"),
           ("state", r"mientras|durante"), ("option", r"donde"), ("if", r"si|en\s+caso\s+de")),
}
CONDITION_KINDS = ("event", "state", "option", "if", "proviso", "exception", "override")

_COMPARATORS: tuple[tuple[str, str], ...] = (
    ("le", r"no(?:t)?\s+(?:more|later|longer|greater|higher)\s+than|at\s+(?:the\s+)?(?:most|latest)|up\s+to(?:\s+a\s+maximum\s+of)?|a?\s*maximum\s+(?:of\s+)?|max\.?|(?:must|shall|may|does|do)\s+not\s+exceed|not\s+exceed(?:ing)?|within|≤|<=|"
           r"niet\s+(?:meer|later|langer|hoger|groter)(?:\s+(?:zijn|worden|duren))?\s+dan|ten\s+hoogste|hoogstens|maximaal|uiterlijk|binnen|niet\s+overschrijden|"
           r"nicht\s+(?:mehr|länger|später|höher)\s+als|höchstens|maximal|innerhalb\s+von|spätestens|"
           r"pas\s+plus\s+de|au\s+(?:maximum|plus)|dans\s+(?:un\s+délai\s+de|les)|ne\s+dépasse\s+pas|"
           r"no\s+más\s+de|como\s+máximo|a\s+más\s+tardar|dentro\s+de|en\s+un\s+plazo\s+de"),
    ("ge", r"no(?:t)?\s+(?:less|fewer|earlier|lower|shorter)\s+than|at\s+least|a?\s*minimum\s+(?:of\s+)?|min\.|≥|>=|"
           r"niet\s+(?:minder|eerder|lager|korter)(?:\s+(?:zijn|worden|duren))?\s+dan|ten\s*minste|minstens|minimaal|"
           r"nicht\s+(?:weniger|früher)\s+als|mindestens|wenigstens|"
           r"au\s+(?:moins|minimum)|pas\s+moins\s+de|al\s+menos|como\s+mínimo|no\s+menos\s+de"),
    ("lt", r"(?:less|fewer|lower|shorter|faster|under)\s+than|below|under|<|(?:minder|lager|korter|sneller)(?:\s+(?:zijn|worden|duren))?\s+dan|onder|weniger\s+als|unter|moins\s+de|menos\s+de"),
    ("gt", r"(?:more|greater|higher|longer)\s+than|above|over|exceed(?:s|ing)?|>|(?:meer|hoger|langer|groter)(?:\s+(?:zijn|worden|duren))?\s+dan|boven|mehr\s+als|über|plus\s+de|más\s+de"),
    ("approx", r"about|approximately|around|roughly|circa|ca\.|ongeveer|ungefähr|etwa|environ|aproximadamente|~|≈"),
    ("eq", r"exactly|equal\s+to|precisely|precies|gelijk\s+aan|genau|exactement|exactamente|="),
)
_COMPARATOR_RE = tuple((name, re.compile(rf"(?:(?<=\s)|^|(?<=[(\[]))(?:{p})\s*(?:the\s+|a\s+|de\s+|den\s+)?(?:[\w]+\s*\(\s*)?$", re.I)) for name, p in _COMPARATORS)
_NEGATION_RE = re.compile(r"\b(?:no|not|niet|nicht|pas)\b", re.I)
_AFTER_RE = ((re.compile(r"^\s*(?:or|of|oder|ou|o)\s+(?:less|fewer|lower|below|minder|lager|weniger|moins|menos)\b", re.I), "le"),
             (re.compile(r"^\s*(?:or|of|oder|ou|o)\s+(?:more|higher|above|longer|meer|hoger|mehr|plus|más)\b", re.I), "ge"),
             (re.compile(r"^\s*(?:maximum|max\.?|at\s+most)\b", re.I), "le"), (re.compile(r"^\s*(?:minimum|min\.?(?!\w)|at\s+least)\b", re.I), "ge"))

_UNIT_WORDS: dict[str, str] = {}
for _symbol, _names in {
    "ms": "ms msec millisecond milliseconds milliseconde milliseconden millisekunde millisekunden millisecondes milisegundo milisegundos",
    "s": "s sec secs second seconds seconde seconden sekunde sekunden secondes segundo segundos",
    "min": "min mins minute minutes minuut minuten minuto minutos", "h": "h hr hrs hour hours uur uren stunde stunden heure heures hora horas",
    "d": "day days dag dagen tag tage tagen jour jours día días", "week": "week weeks weken woche wochen semaine semaines semana semanas",
    "month": "month months maand maanden monat monate monaten mois mes meses", "year": "year years yr yrs jaar jaren jahr jahre jahren an ans année années año años",
    "mm": "mm millimetre millimetres millimeter millimeters", "cm": "cm centimetre centimetres centimeter centimeters", "m": "m metre metres meter meters mètre mètres metro metros",
    "km": "km kilometre kilometres kilometer kilometers", "m^2": "m2 m² sqm", "m^3": "m3 m³", "g": "g gram grams gramme grammes gramm", "kg": "kg kilogram kilograms kilo",
    "t": "tonne tonnes", "L": "l litre litres liter liters", "W": "w watt watts", "kW": "kw", "kWh": "kwh", "V": "volt volts", "°C": "°c celsius", "%": "% percent procent prozent",
    "km/h": "km/h", "m/s": "m/s", "Pa": "pa", "kPa": "kpa", "MPa": "mpa", "N": "newton", "kN": "kn", "dB": "db", "lx": "lux", "Hz": "hz", "kHz": "khz", "MHz": "mhz", "GHz": "ghz",
    "B": "byte bytes", "kB": "kb", "MB": "mb", "GB": "gb", "TB": "tb", "EUR": "eur euro euros €", "USD": "usd dollar dollars $", "GBP": "gbp £", "AWG": "awg florin afl",
}.items():
    for _name in _names.split():
        _UNIT_WORDS[_name] = _symbol
#: multipliers to a base unit for dimensions that the STEM unit system does not define
EXTRA_UNITS = {"week": ("time", 604800.0), "month": ("calendar_month", 1.0), "year": ("calendar_month", 12.0), "B": ("data", 1.0), "kB": ("data", 1e3), "MB": ("data", 1e6),
               "GB": ("data", 1e9), "TB": ("data", 1e12), "EUR": ("currency_eur", 1.0), "USD": ("currency_usd", 1.0), "GBP": ("currency_gbp", 1.0), "AWG": ("currency_awg", 1.0)}
_NUMBER = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_QUANTITY_RE = re.compile(rf"(?<![\w.,\-/])(?P<cur>[€$£]\s?)?(?P<num>{_NUMBER})(?![\d])(?:\s*\([a-zà-ÿ\- ]+\))?(?:\s*(?:-|–|to|tot|bis|à|and|en|und|et|y)\s*(?P<num2>{_NUMBER}))?\s*\)?\s*(?P<unit>[%°€$£]?[A-Za-zÀ-ÿ²³€$£]*(?:/[a-z]+)?)"
                          rf"(?:\s*(?:\+/-|±)\s*(?P<tol>{_NUMBER})\s*(?P<tolunit>[A-Za-z%°²³]*))?", re.I)
_RATE_RE = re.compile(r"^\s*(?:per|pro|par|por|/)\s*([A-Za-zÀ-ÿ]+)", re.I)
_BETWEEN_RE = re.compile(r"(?:between|from|tussen|van|zwischen|von|entre|de)\s*$", re.I)
_REFERENCE_RE = re.compile(r"(?:\b(?:sections?|articles?|art|artikel(?:en|s)?|artículos?|clauses?|clausule|paragraphs?|para|lid|leden|chapter|hoofdstuk|annex|bijlage|appendix|schedule|table|tabel|figure|figuur|fig|iso|iec|ieee|en|nen|din|"
                           r"version|versie|revision|step|stap|phase|fase|level|item|no|nr|number|requirement|req|page|p)\.?\s*|§\s*|#\s*)$", re.I)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december|januari|februari|maart|mei|juni|juli|augustus|oktober)\s+\d{4}|"
                      r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4})\b", re.I)
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*|\d+(?:[.,]\d+)*", re.UNICODE)
_NOT_UNITS = frozenset("and or of the to en und et y a an at in on for is are per").union(*(STOPWORDS[k] for k in LANGUAGES))

_ABBREVIATIONS = frozenset(("e.g i.e etc art arts no nos nr vs cf approx max min fig sec para dr mr mrs ms prof inc ltd co corp st al resp incl excl est dept ca "
                            "bijv bv d.w.z o.a m.b.t enz z.b bzw usw d.h ggf abs p.ex c.-à-d ej p.ej u.s u.k").split())
_BULLET_RE = re.compile(r"[ \t]*(?P<label>(?:[-*•–]|\(?(?:\d{1,3}(?:\.\d{1,3}){0,4}|[a-z]|[ivx]{1,5})[.)]|\d{1,3}(?:\.\d{1,3}){1,4}|[A-Z][A-Z0-9]{0,9}-\d{1,6}[:.)]?))(?:[ \t]+)(?=\S)")
_HEADING_RE = re.compile(r"[ \t]*#{1,6}[ \t]+\S")


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Segment:
    """One sentence or list item. ``lead`` is the index of the introducing segment that ends in a colon."""

    index: int
    start: int
    end: int
    text: str
    kind: str                      # sentence | item | heading
    label: Optional[str] = None
    lead: Optional[int] = None


@dataclass(frozen=True)
class Modal:
    modality: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Condition:
    kind: str
    cue: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Quantity:
    start: int
    end: int
    text: str
    value: float
    upper: Optional[float]
    comparator: Optional[str]      # le ge lt gt eq approx between, or None when the text states no relation
    unit: Optional[str]            # canonical symbol, or the noun that follows the number
    tolerance: Optional[float] = None
    cue_negated: bool = False      # the relation carries its own negation ("not exceed", "no later than")


# --------------------------------------------------------------------------- language and words
def detect_language(text: str, *, minimum: int = 2) -> Optional[str]:
    """Language with the most function-word hits, or ``None`` when too few hits or no clear winner."""
    tokens = [w.lower() for w in _WORD_RE.findall(text[:20000])]
    scores = sorted(((sum(t in _STOP[lang] for t in tokens), lang) for lang in LANGUAGES), reverse=True)
    best, second = scores[0], scores[1]
    return best[1] if best[0] >= minimum and best[0] > second[0] * 1.15 else None


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


@lru_cache(maxsize=16384)
def _stem(word: str, lang: str) -> str:
    if lang == "en" and len(word) > 3:
        for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
                word = word[: len(word) - len(suffix)] + repl
                break
        if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "aeiouls":
            word = word[:-1]
        return word[:-1] if len(word) > 4 and word.endswith("e") else word
    return word


def content_words(text: str, lang: str) -> frozenset[str]:
    """Lower-cased words without function words, modals and numbers; light suffix folding for English."""
    stop = STOPWORDS[lang]
    return frozenset(_stem(w, lang) for w in words(text) if w not in stop and not w[0].isdigit() and len(w) > 1 and w != "not")


def similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Jaccard similarity; two empty sets are not similar."""
    union = left | right
    return len(left & right) / len(union) if union else 0.0


# --------------------------------------------------------------------------- segmentation
def segment(text: str) -> list[Segment]:
    """Sentences, list items and headings in order; whitespace between them belongs to none."""
    out: list[Segment] = []
    lead: Optional[int] = None
    for start, end, kind, label in _blocks(text):
        if kind != "item" and lead is not None and out and out[-1].kind == "item":
            lead = None
        for s, e in _sentences(text, start, end) if kind != "heading" else [(start, end)]:
            piece = text[s:e]
            out.append(Segment(len(out), s, e, piece, kind, label, lead if kind == "item" and s == start else None))
            label = None
        if kind == "sentence":
            lead = len(out) - 1 if out and out[-1].text.rstrip().endswith(":") else None
    return out


def _blocks(text: str) -> Iterable[tuple[int, int, str, Optional[str]]]:
    current: Optional[list] = None
    pos = 0
    for line in text.splitlines(keepends=True):
        start, pos = pos, pos + len(line)
        body = line.strip()
        if not body:
            if current:
                yield tuple(current)  # type: ignore[misc]
            current = None
            continue
        first = start + len(line) - len(line.lstrip())
        last = start + len(line.rstrip())
        bullet, heading = _BULLET_RE.match(line), _HEADING_RE.match(line)
        if heading:
            if current:
                yield tuple(current)  # type: ignore[misc]
            yield first + len(body) - len(body.lstrip("# \t")), last, "heading", None
            current = None
        elif bullet:
            if current:
                yield tuple(current)  # type: ignore[misc]
            current = [start + bullet.end(), last, "item", bullet.group("label").strip()]
        elif current and not (current[2] == "item" and first == start and body[0].isupper()):
            current[1] = last                          # continuation; a capital at the left margin after a list starts anew
        elif current:
            yield tuple(current)  # type: ignore[misc]
            current = [first, last, "sentence", None]
        else:
            current = [first, last, "sentence", None]
    if current:
        yield tuple(current)  # type: ignore[misc]


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    out, begin = [], start
    for m in re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)|:(?=\s*$)").finditer(text, start, end):
        if text[m.start()] == ".":
            before = re.search(r"[\w.\-]+$", text[begin:m.start()])
            token = before.group(0).lower() if before else ""
            nxt = text[m.end():end].lstrip()[:1]
            gap = text[m.end():end][: len(text[m.end():end]) - len(text[m.end():end].lstrip())]
            ends = nxt.isupper() and ("\n" in gap or re.search(r"\d\s*$", text[begin:m.start() - len(token)]))      # "10 min. Users ..."
            if (token in _ABBREVIATIONS and not ends) or (len(token) == 1 and text[m.start() - 1].isupper() and "\n" not in gap and not re.search(r"\d\s*°?\s*$", text[begin:m.start() - 1])) or (nxt and nxt.islower()):
                continue
        out.append((begin, m.end()))
        begin = m.end() + len(text[m.end():end]) - len(text[m.end():end].lstrip())
    if begin < end:
        out.append((begin, end))
    return [(s, e) for s, e in out if text[s:e].strip()]


# --------------------------------------------------------------------------- modality and conditions
@lru_cache(maxsize=None)
def _modal_patterns(lang: str) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple((name, re.compile(p, re.I)) for name, p in _MODALS[lang])


def modals(text: str, lang: str) -> list[Modal]:
    """Non-overlapping modal expressions in text order. A negated form always wins over the plain verb inside it."""
    taken: list[Modal] = []
    for name, pattern in _modal_patterns(lang):
        for m in pattern.finditer(text):
            if not any(m.start() < t.end and t.start < m.end() for t in taken):
                taken.append(Modal(name, m.start(), m.end(), m.group(0)))
    return sorted(taken, key=lambda t: t.start)


@lru_cache(maxsize=None)
def _condition_pattern(lang: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w\-])(?:" + "|".join(f"(?P<{k}_>{p})" for k, p in _CONDITIONS[lang]) + r")(?![\w\-])", re.I)


def conditions(text: str, lang: str) -> list[Condition]:
    """Condition and exception clauses: from the cue to the next comma, cue or the end of the sentence.

    A leading clause ("When x, the system shall ...") ends at its comma; without a comma it ends before the first modal.
    """
    cues = [(m.start(), m.end(), next(k[:-1] for k, v in m.groupdict().items() if v), m.group(0)) for m in _condition_pattern(lang).finditer(text)]
    verbs = modals(text, lang)
    out: list[Condition] = []
    for i, (start, after, kind, cue) in enumerate(cues):
        if out and start < out[-1].end:
            continue
        limit = next((c[0] for c in cues[i + 1:] if c[2] in ("exception", "override", "proviso") or kind in ("exception", "override", "proviso")), len(text))
        stop = _comma(text, after, limit)
        verb = next((v.start for v in verbs if v.start >= after), None)
        if stop == limit and verb is not None and verb < limit and text[:start].strip(" ,(") == "":
            continue                                   # a leading cue without a delimiter: its extent is not determinable
        body = text[start:stop].rstrip(" .;,:")
        if len(body) > after - start:
            out.append(Condition(kind, cue, start, start + len(body), body))
    return out


def undelimited_condition(text: str, lang: str) -> Optional[str]:
    """Kind of a sentence-initial condition whose end cannot be determined (no comma), else ``None``."""
    m = _condition_pattern(lang).match(text.lstrip())
    offset = len(text) - len(text.lstrip())
    if m is None or any(c.start == offset for c in conditions(text, lang)):
        return None
    return next(k[:-1] for k, v in m.groupdict().items() if v)


def _comma(text: str, start: int, limit: int) -> int:
    depth = 0
    for i in range(start, limit):
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth <= 0 and ch in ",;" and not (0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()):
            return i
    return limit


def main_clause(text: str, conds: Iterable[Condition]) -> str:
    """The sentence without its condition clauses."""
    out, pos = [], 0
    for c in sorted(conds, key=lambda c: c.start):
        out.append(text[pos:c.start])
        pos = c.end
    out.append(text[pos:])
    return re.sub(r"\s+", " ", " ".join(out)).strip(" ,;.")


# --------------------------------------------------------------------------- quantities
def parse_number(raw: str) -> float:
    """``1,000.5``, ``1.000,5``, ``2,5`` and ``2.5``; a single separator before exactly three digits groups thousands."""
    raw = raw.strip()
    if "." in raw and "," in raw:
        decimal = "." if raw.rfind(".") > raw.rfind(",") else ","
        return float(raw.replace("," if decimal == "." else ".", "").replace(decimal, "."))
    if re.fullmatch(r"[1-9]\d{0,2}(?:[.,]\d{3})+", raw):
        return float(re.sub(r"[.,]", "", raw))
    return float(raw.replace(",", "."))


def unit_symbol(word: str) -> Optional[str]:
    """Canonical symbol of a unit word, or ``None``. ``m`` and ``M`` prefixes are taken from the exact spelling first."""
    if word in {"MW", "mW", "kW", "W", "MPa", "kPa", "Pa", "GB", "MB", "kB", "KB", "TB", "A", "V", "K", "N", "J", "kJ", "MJ"}:
        return "kB" if word == "KB" else word
    return _UNIT_WORDS.get(word.lower())


def quantities(text: str) -> list[Quantity]:
    """Numbers with their unit and stated relation. Section numbers, dates, versions and standards are not quantities."""
    dates = [m.span() for m in _DATE_RE.finditer(text)]
    out: list[Quantity] = []
    for m in _QUANTITY_RE.finditer(text):
        if re.search(r"\d\($", text[max(0, m.start() - 2):m.start()]) or any(s <= m.start("num") < e for s, e in dates) or _REFERENCE_RE.search(text[max(0, m.start() - 24):m.start()]):
            continue
        word, end = m.group("unit") or "", m.end("num2") if m.group("num2") else m.end("num")
        if m.group("cur"):
            symbol = unit_symbol(m.group("cur").strip())
        else:
            if not word:
                follow = re.match(r"\s*\)?\s*([A-Za-zÀ-ÿ%°]+)", text[end:])
                word = follow.group(1) if follow else ""
            symbol = unit_symbol(word) if word else None
            if symbol is not None:
                end = m.end("unit") if m.group("unit") else text.index(word, end) + len(word)
            elif word and word.lower() not in _NOT_UNITS and word.isalpha() and len(word) > 1:
                symbol = _stem(word.lower(), "en")
                end = text.index(word, end) + len(word)
        rate = _RATE_RE.match(text[end:]) if symbol else None
        if rate:
            per = unit_symbol(rate.group(1)) or _stem(rate.group(1).lower(), "en")
            symbol, end = f"{symbol}/{per}", end + rate.end()
        value, upper = parse_number(m.group("num")), parse_number(m.group("num2")) if m.group("num2") else None
        before, comparator = text[max(0, m.start() - 60):m.start()], None
        if upper is not None:
            comparator = "between" if upper >= value and (_BETWEEN_RE.search(before) or re.search(r"\d\s*(?:-|–|to|tot|bis|à)\s*\d", m.group(0))) else None
            if comparator is None:
                upper = None
        cue = None
        if comparator is None:
            for name, p in _COMPARATOR_RE:
                cue = p.search(before)
                if cue:
                    comparator = name
                    break
        if comparator is None:
            comparator = next((name for p, name in _AFTER_RE if p.match(text[end:])), None)
        tol = parse_number(m.group("tol")) if m.group("tol") else None
        if tol is not None:
            end = m.end()
        out.append(Quantity(m.start(), end, text[m.start():end], value, upper, comparator, symbol, tol,
                            bool(cue and _NEGATION_RE.search(cue.group(0)))))
    return out


_INVERSE = {"gt": "le", "ge": "lt", "lt": "ge", "le": "gt"}


def required_relation(quantity: Quantity, modality: Optional[str]) -> Optional[str]:
    """The relation that satisfies the sentence: "must not take longer than 5 s" requires ``le 5 s``."""
    if modality == "prohibited" and not quantity.cue_negated:
        return _INVERSE.get(quantity.comparator or "", quantity.comparator)
    return quantity.comparator


def date_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in _DATE_RE.finditer(text)]


__all__ = ["CONDITION_KINDS", "Condition", "EXTRA_UNITS", "LANGUAGES", "MODALITIES", "Modal", "Quantity", "STOPWORDS", "Segment", "conditions", "content_words", "date_spans",
           "detect_language", "main_clause", "modals", "parse_number", "quantities", "required_relation", "segment", "similarity",
           "undelimited_condition", "unit_symbol", "words"]
