"""Lightweight multilingual query detection, entity extraction, and query planning."""

from __future__ import annotations

import re
from typing import Any


_HI_TO_EN = {
    "शैक्षणिक वर्ष": "academic year", "पारिवारिक आय": "household income", "वार्षिक आय": "annual income",
    "काम-दिन": "person-days", "फसल नुकसान": "crop loss", "अधिकतम": "maximum", "कम से कम": "at least",
    "प्रति दिन": "per day", "प्रति मौसम": "per season", "प्रति माह": "per month", "सवेतन": "paid",
    "आयु": "age", "वार्षिक": "annual", "पारिवारिक": "household", "परिवार": "household", "आय": "income",
    "सीमा": "limit", "कितने": "how many", "कितनी": "how much", "कितना": "how much", "क्या": "what",
    "फीस": "tuition", "पाठ्यक्रम": "course", "वर्ष": "year", "महीने": "months", "मासिक": "monthly",
    "मजदूरी": "wage", "काम-दिन": "person-days", "भूमि": "land", "हेक्टेयर": "hectares", "फसल": "crop",
    "नुकसान": "loss", "सहायता": "assistance", "मौसम": "season", "आवेदन": "application", "अंतिम": "deadline",
    "जाँच": "diagnostics", "सेवाएँ": "services", "शामिल": "covered", "बाहर": "excluded", "नहीं": "not",
    "उपस्थिति": "attendance", "राशि": "amount", "कामगार": "workers", "कारोबार": "turnover", "अनुदान": "grant",
    "अंशदान": "contribution", "स्वयं": "own", "दिव्यांगता": "disability", "आयु": "age", "सीमा": "limit",
    "वेबसाइट": "website", "संकेतस्थल": "website", "अस्वीकृत": "rejected", "अपील": "appeal", "समिति": "committee",
    "निर्णय": "decision", "दिनों": "days", "कितने": "how many", "उम्र": "age", "पात्रता": "eligibility",
    "छात्र": "student", "लाभ": "benefit", "प्रक्रिया": "procedure", "दस्तावेज़": "documents",
}
_MR_TO_EN = {
    "वार्षिक उत्पन्न": "annual income", "कौटुंबिक उत्पन्न": "household income", "पीक नुकसान": "crop loss",
    "प्रत्येक हंगामात": "per season", "दरमहा": "monthly", "किमान": "at least", "जास्तीत जास्त": "maximum",
    "वय": "age", "वार्षिक": "annual", "कौटुंबिक": "household", "उत्पन्न": "income", "मर्यादा": "limit",
    "काय": "what", "किती": "how much", "शैक्षणिक": "academic", "शुल्क": "tuition", "अभ्यासक्रम": "course",
    "वर्षे": "years", "वेतन": "wage", "दिवस": "days", "कुटुंब": "household", "सशुल्क": "paid",
    "कामगार": "workers", "उलाढाल": "turnover", "अनुदान": "grant", "स्वतःचा": "own", "वाटा": "contribution",
    "शेतकरी": "farmer", "जमीन": "land", "हेक्टर": "hectares", "पीक": "crop", "नुकसान": "loss",
    "मदत": "assistance", "हंगामी": "seasonal", "हंगाम": "season", "अर्ज": "application", "मुदत": "deadline",
    "व्हाउचर": "voucher", "तपासण्या": "diagnostics", "सेवा": "services", "वगळल्या": "excluded", "नाही": "not",
    "उपस्थिती": "attendance", "रक्कम": "amount", "मासिक": "monthly", "महिन्यांपर्यंत": "months",
    "दिव्यांगत्व": "disability", "प्रमाणपत्र": "certificate", "कमाल": "maximum", "किमान": "minimum",
    "संकेतस्थळाचा": "website", "अर्ज": "application", "स्वीकारणाऱ्या": "accepting", "नाकारलेल्या": "rejected",
    "अपील": "appeal", "समिती": "committee", "किती": "how many", "दिवसांत": "days", "निर्णय": "decision",
    "काय": "what", "पात्रता": "eligibility", "सीमा": "limit", "साठी": "for", "मिळू": "receive",
}

_HI_MARKERS = {"है", "क्या", "कितनी", "कितना", "लिए", "महीने", "नहीं", "भत्ता", "आवेदन", "अधिकतम", "पात्र", "सीमा"}
_MR_MARKERS = {"आहे", "काय", "किती", "साठी", "वगळल्या", "उलाढाल", "मिळते", "दिवसांत", "शेतकरी", "मर्यादा", "रक्कम"}

_STOP = {
    "what", "are", "is", "the", "for", "and", "how", "much", "many", "does", "do", "a", "an", "of", "to", "in", "on", "per", "with", "be", "or", "it", "this", "that", "at", "by", "from", "which", "can", "must", "have", "has", "year", "years", "each", "program", "programs", "scheme", "saarthi", "grant", "support", "application", "applications", "the", "क्या", "है", "के", "की", "का", "लिए", "और", "में", "से", "पर", "एक", "को", "या", "सारथी", "साठी", "आहे", "काय", "आणि", "मध्ये", "किती",
}

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def detect_language(question: str, hint: str | None = None) -> str:
    if hint in {"en", "hi", "mr"}:
        return hint
    lowered = question.lower()
    dev = sum(1 for char in lowered if "\u0900" <= char <= "\u097f")
    if dev == 0:
        return "en"
    mr_score = sum(1 for marker in _MR_MARKERS if marker in lowered)
    hi_score = sum(1 for marker in _HI_MARKERS if marker in lowered)
    return "mr" if mr_score > hi_score else "hi"


def _local_translation(question: str, language: str) -> str:
    text = question.translate(_DIGITS)
    mapping = _HI_TO_EN if language == "hi" else _MR_TO_EN
    output_terms: list[str] = []
    for source in sorted(mapping, key=len, reverse=True):
        if source in text:
            output_terms.append(mapping[source])
    # Devanagari words not in the glossary remain in the original query variant.
    numbers = re.findall(r"\d+(?:[,.]\d+)?", text)
    output_terms.extend(numbers)
    return " ".join(dict.fromkeys(output_terms))


def query_intent(question: str) -> str:
    q = question.lower()
    mappings = [
        ("exclusions", ("exclude", "excluded", "not covered", "वगळ", "बाहेर", "शामिल नहीं", "नहीं हैं")),
        ("eligibility", ("eligible", "eligibility", "पात्र", "योग्य", "सीमा", "मर्यादा", "income", "आयु", "वय")),
        ("application", ("application", "अर्ज", "आवेदन", "दस्तावेज", "कागदपत्र")),
        ("benefit", ("how much", "कितना", "कितनी", "किती", "रक्कम", "राशि", "benefit", "अनुदान", "मदत")),
    ]
    for intent, terms in mappings:
        if any(term in q for term in terms):
            return intent
    return "general"


def query_intents(question: str, translated: str = "") -> list[str]:
    q = f"{question} {translated}".lower()
    found = []
    groups = {
        "eligibility": ("eligible", "eligibility", "age", "income", "threshold", "criteria", "worker", "turnover", "hectare", "land", "crop loss", "पात्र", "आयु", "वय", "उत्पन्न", "कामगार", "उलाढाल", "हेक्टर", "जमीन", "पीक नुकसान"),
        "benefit": ("amount", "benefit", "stipend", "cap", "cover", "wage", "maximum", "max", "assistance", "seasonal", "मजदूरी", "रक्कम", "वेतन", "मदत", "सहायता", "अधिकतम", "कमाल", "मौसम"),
        "application": ("application", "deadline", "submit", "documents", "procedure", "आवेदन", "दस्तावेज", "अर्ज", "कागदपत्र", "मुदत"),
        "exclusions": ("exclude", "excluded", "not covered", "not included", "नहीं", "बाहर", "वगळ", "समाविष्ट नाही"),
    }
    for intent, terms in groups.items():
        if any(term in q for term in terms):
            found.append(intent)
    if re.search(r"\b(?:how|where|when|can|should)\b.{0,24}\bapply\b|\bapply\s+for\b", q):
        found.append("application")
    eligibility_context = any(term in q for term in ("age", "income", "eligible", "eligibility", "worker", "turnover", "land", "crop loss", "threshold", "पात्र", "आयु", "वय", "उत्पन्न", "कामगार", "उलाढाल", "जमीन", "हेक्टर"))
    if "limit" in q and not eligibility_context and "benefit" not in found:
        found.append("benefit")
    if "how much" in q and "income" not in q and "age" not in q and "eligibility" not in q and "benefit" not in found:
        found.append("benefit")
    return found or ["general"]


_EXPANSION_TERMS = {
    "eligibility": "eligibility criteria requirements threshold age income qualification",
    "benefit": "benefits amount maximum cap payment reimbursement stipend allowance",
    "application": "application procedure apply submit documents filing deadline",
    "exclusions": "exclusions not covered limitations restrictions",
    "general": "scheme rules conditions requirements",
}


def important_terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", text.lower().translate(_DIGITS))
    return list(dict.fromkeys(word for word in words if len(word) > 1 and word not in _STOP))


def plan_query(question: str, language_hint: str | None = None) -> dict[str, Any]:
    language = detect_language(question, language_hint)
    translated = question if language == "en" else _local_translation(question, language)
    intents = query_intents(question, translated)
    intent_terms = " ".join(_EXPANSION_TERMS[item] for item in intents)
    support_query = question if language == "en" else f"{question} {translated}".strip()
    expanded = f"{support_query} {intent_terms}".strip()
    translated_expansion = f"{translated} {intent_terms}".strip()
    entities = list(dict.fromkeys(
        re.findall(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3}\b", question)
        + re.findall(r"\d+(?:[,.]\d+)?\s*(?:%|percent|INR|hectares?|years?|days?)?", question, flags=re.I)
    ))
    return {
        "original_query": question,
        "language": language,
        "intent": intents[0],
        "intents": intents,
        "entities": entities,
        "translated_query": translated,
        "support_query": support_query,
        "expanded_query": expanded,
        "query_variants": list(dict.fromkeys([question, translated_expansion])),
        "important_terms": important_terms(expanded),
        "translation_method": "offline phrase and term glossary" if language != "en" else "not required",
    }


def repair_query(plan: dict[str, Any]) -> str:
    """One bounded reformulation attempt; keep the user's original words in the plan."""
    additions = {
        "eligibility": "eligible requirements age household income limit qualification",
        "application": "application apply procedure documents deadline submit",
        "benefit": "benefit amount maximum cap per year payment",
        "exclusions": "excluded not covered restriction limitation",
        "general": "scheme conditions eligibility benefits requirements",
    }
    return f"{plan['expanded_query']} {additions.get(plan['intent'], additions['general'])}".strip()
