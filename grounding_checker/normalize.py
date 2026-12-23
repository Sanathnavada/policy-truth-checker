"""Conservative text normalization and typed quantity tokens.

The same canonical form is used for strict alignment; looser tokens are used
only for retrieval. Do not remove conditions or polarity from verification.
"""
from __future__ import annotations

from decimal import Decimal
import re
import unicodedata


NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
NUMBERS.update(dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))))
ONES = "|".join(list(NUMBERS)[1:10])
TENS = "|".join(word for word, value in NUMBERS.items() if value >= 20)
NUMBER_WORD = rf"(?:{TENS})(?:[- ](?:{ONES}))?|(?:{'|'.join(NUMBERS)})"
# The final value is one token even when it contains a thousands separator.
NUMBER = rf"(?:\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?|\d+(?:\.\d+)?|{NUMBER_WORD})"
UNIT = r"(?:working |business |calendar |consecutive working |consecutive )?(?:days?|hours?|minutes?|weeks?|months?|years?|points?|times?|percent|%)"
CURRENCY = re.compile(rf"(?<!\w)(?P<currency>₹|\$|€|£|inr\s+|usd\s+|eur\s+|gbp\s+)\s*(?P<number>{NUMBER})(?!\w|\.\d)")
QUANTITY = re.compile(rf"(?<![\w.])(?P<number>{NUMBER})[- ]+(?P<unit>{UNIT})(?!\w)")
PERIOD = re.compile(r"\b(per|each|every)\s+(calendar year|financial year|year|month|week|day)\b")
TOKEN = re.compile(r"<q:[a-z-]+:\d+(?:\.\d+)?>|<period:[a-z-]+>|[^\W_]+(?:['’][^\W_]+)?|[^\w\s]", re.UNICODE)


# These substitutions are deliberately narrow and preserve policy qualifiers.
PHRASES = (
    (r"\bcan\s*not\b", "can not"),
    (r"\bcan't\b", "can not"),
    (r"\b(?:do|does)n't\b", "do not"),
    (r"\bmustn't\b", "must not"),
    (r"\bcarried over\b|\brolled over\b", "carried forward"),
    (r"\bcarry over\b|\broll over\b", "carry forward"),
    (r"\bthe following year\b|\bthe next year\b", "next year"),
    (r"\bthe following financial year\b", "the next financial year"),
    (r"\bcertification examinations\b", "certification exams"),
    (r"\btwice(?=\s+(?:per|each|every|a)\b)", "2 times"),
    (r"\bonce(?=\s+(?:per|each|every|a)\b)", "1 time"),
    (r"\bcarried forward (?:into|to) next year\b", "carried forward to next year"),
)
CURRENCY_CODE = {"₹": "inr", "$": "dollar", "€": "eur", "£": "pound"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().rstrip(".!?").strip()


def _value(text: str) -> Decimal:
    if text[0].isdigit():
        return Decimal(text.replace(",", ""))
    return Decimal(sum(NUMBERS[word] for word in re.split(r"[- ]+", text)))


def _fmt(number: Decimal) -> str:
    # Fixed representation without Decimal.normalize() rounding large amounts.
    value = format(number, "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def _currency(match: re.Match) -> str:
    currency = match["currency"].strip()
    return f"<q:currency-{CURRENCY_CODE.get(currency, currency)}:{_fmt(_value(match['number']))}>"


def _quantity(match: re.Match) -> str:
    number = _value(match["number"])
    unit = match["unit"]
    unit = unit[:-1] if unit.endswith("s") else unit
    # Equivalence between elapsed time units is safe only for clearly expressed
    # durations. Keep working/calendar days and leave entitlements distinct.
    before = match.string[:match.start()]
    if re.search(r"\b(?:within|after|for)\s*$", before) and unit in {"day", "hour", "minute"}:
        number *= {"day": 1440, "hour": 60, "minute": 1}[unit]
        unit = "elapsed-minute"
    return f"<q:{unit.replace(' ', '-')}:{_fmt(number)}>"


def canonical(text: str) -> tuple[str, ...]:
    text = normalize(text)
    for pattern, replacement in PHRASES:
        text = re.sub(pattern, replacement, text)
    text = CURRENCY.sub(_currency, text)
    text = QUANTITY.sub(_quantity, text)
    text = PERIOD.sub(lambda m: f"<period:{m[2].replace(' ', '-')}>", text)
    return tuple(TOKEN.findall(text))


def is_quantity(token: str) -> bool:
    return token.startswith("<q:")


def quantity_slot(token: str) -> str:
    return token.rsplit(":", 1)[0] + ">" if is_quantity(token) else token


# Generic participants and verbs are weak retrieval anchors. Polarity, modality,
# roles and scope remain intact in canonical(), even when ignored for retrieval.
STOP = frozenset(("a an and are as at be by for from in is it of on or that the their then to was were when will with you your "
                  "this these those they them we our i he she its has have had may can must should not do does did "
                  "employee employees customer customers company staff person people eligible approved all every each "
                  "provide provides receive receives include includes request requests get gets available using used "
                  "under per within up one two three once times day days year years month months annual").split())
# A narrow retrieval vocabulary: these rewrites affect ranking, not verdicts.
RETRIEVAL_ALIASES = {
    "staff": "employee", "employees": "employee", "customers": "customer",
    "approval": "approve", "approved": "approve", "approves": "approve",
    "booked": "book", "booking": "book", "books": "book",
    "purchases": "purchase", "purchasing": "purchase", "buying": "purchase",
    "examination": "exam", "examinations": "exam", "exams": "exam",
    "refunds": "refund", "refunded": "refund", "reimbursed": "reimburse",
    "reimbursable": "reimburse", "reimbursement": "reimburse",
    "returns": "return", "returned": "return", "fees": "fee", "claims": "claim",
    "payments": "payment", "devices": "device", "passwords": "password",
    "remotely": "remote", "learning": "learn", "training": "learn",
    "sickness": "sick", "remaining": "unused", "funds": "allowance",
    "discovering": "discovery", "lost": "missing", "laptops": "laptop",
}


def retrieval_terms(text: str) -> tuple[str, ...]:
    terms = []
    for token in canonical(text):
        if is_quantity(token):
            # Use quantity TYPE as a weak anchor, not value, so a changed value
            # does not hide the very source that refutes it.
            continue
        if token.startswith("<period:") or not token.isalnum() or token in STOP:
            continue
        terms.append(RETRIEVAL_ALIASES.get(token, token))
    return tuple(terms)
