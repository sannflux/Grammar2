"""Grammar Flashcards: type a grammar name, get an Anki-ready .txt file.

    streamlit run app.py

API key: add GEMINI_API_KEY to .streamlit/secrets.toml (or to the environment),
or paste it into the app when it asks.

The file uses the same layout as the Vocab App export (tab-separated, HTML):
    Front: a short English sentence with the grammar structure highlighted
    Back : grammar name + pattern, the specific use (a few Indonesian words), the Indonesian translation
Gemini decides how many cards the grammar point needs and only returns structured
JSON. This script builds every tab and HTML tag itself, so the model's formatting
can never break the import file.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from datetime import datetime

import streamlit as st

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
MODEL_CHOICES = {
    "Gemini 3.8 Flash (recommended)": "gemini-3.8-flash",
    "Gemini 3.5 Flash (runs as 3.6 Flash)": "gemini-3.5-flash",
    "Gemini 3.5 Flash-Lite (fast, cheap)": "gemini-3.5-flash-lite",
    "Gemini 2.5 Flash (runs as 3.5 Flash-Lite)": "gemini-2.5-flash",
    "Gemini 2.5 Flash-Lite (past users only)": "gemini-2.5-flash-lite",
    "Gemini 4 Carbon (best quality, slow)": "gemini-4-carbon",
}
CUSTOM_MODEL = "Other (type a model ID)"
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
REQUEST_TIMEOUT_MS = 300_000

MIN_CARDS, MAX_CARDS = 3, 20   # Gemini decides the count; fewer than MIN_CARDS good cards trigger one more round
MAX_ROUNDS = 2       # the first round plus at most one more
MAX_SPANS = 3        # highlighted parts per sentence (split structures like if ... would)
MIN_WORDS, MAX_WORDS = 4, 14   # hard limits for a sentence; the prompt asks for 6 to 10 words
MAX_USE_WORDS = 14             # hard limit for the Use note; the prompt asks for 3 to 8 words
SIMILARITY = 0.7     # shared-word ratio at which two sentences count as duplicates
MAX_TOPIC_CHARS, MAX_EXTRA_CHARS = 120, 400

ACCENT = "#E67E22"
NOTE_LABEL = "Use"

# ----------------------------------------------------------------------------
# Prompts and JSON schemas
# ----------------------------------------------------------------------------
GENERATE_SYSTEM = """\
You write Anki flashcards that teach ONE English grammar point to an Indonesian learner of English. Each card is a short, standalone English sentence that shows the grammar point, its Indonesian translation, and a very short Indonesian note about the specific use.

HOW MANY CARDS
- You decide how many cards the grammar point needs. First fill "plan": one short English phrase per card, naming the use or form that card teaches. List every genuinely different use or form a learner needs: the main meanings, affirmative, negative and question forms, typical time words or collocations, and how it differs from the structure learners confuse it with.
- Most grammar points need 6 to 12 cards. A narrow point needs fewer (at least 3), a broad one more (never more than 20). Never pad the plan with near-duplicates, and never leave out an important use just to stay short.
- Then write exactly one card per plan item, in the same order, from the most common, basic use to the more advanced ones.

SENTENCES
- Natural, correct, idiomatic English that a real person would say or a contemporary novel would contain: concrete and easy to picture. No textbook cliches ("I have a cat", "John eats an apple"), no archaic forms, no trick sentences.
- SHORT: one sentence of 6 to 9 words (10 at most, only when the structure needs it) that is fully understandable without context. Cut every word that does not help: no stacked adjectives, no long place or time phrases.
- A clear, typical example of the target structure, without other tricky grammar that distracts from it.
- If the grammar point is a comparison (for example "used to vs would"), each card shows ONE side and the note says how it differs from the other side. If several grammar points are listed, share the cards between them.
- Vary subjects, verbs and topics (daily life, work, travel, feelings, light story narration). Never repeat the same subject and verb, and never write near-duplicates.
- No emoji, no quotation marks or dialogue unless the grammar point needs them, no real people or brands, nothing offensive or political.

HIGHLIGHTING
- In "sentence", wrap only the words that carry the grammar point in double square brackets, for example: She [[has been working]] here since 2019. A structure split into parts (if ... would, either ... or, inverted questions) gets one [[ ]] per part, at most 3. Never wrap the whole sentence.
- In "translation", wrap the Indonesian words that correspond to the highlighted English the same way. If Indonesian has no counterpart for the structure, leave the translation without brackets.

INDONESIAN
- "translation": natural, everyday Indonesian that a native speaker would really say or write: simple, common wording (for example "kalau" rather than "apabila"), never word-for-word and never stiff or overly formal. Keep the meaning, the time reference and the nuance of the English. Do not translate small words one by one: "belum" already means "not ... yet" (never add "lagi" for yet), and a closing "now" is usually left out.
- "use": a very short Indonesian phrase, 3 to 8 words, no final period, naming the specific use THIS sentence shows (not a general definition). Start with the idea itself, for example "kebiasaan masa lalu yang sudah berhenti", not with a verb such as "menyatakan", "menunjukkan", "menekankan" or "digunakan untuk".

OTHER FIELDS
- "pattern": the formula of the form used in THIS sentence, in conventional notation, short and in the same style on every card. Notation: V1 = base form, V2 = past simple, V3 = past participle, V-ing = -ing form.
- "grammar_name": the standard English name of the grammar point in Title Case (for example Present Perfect Continuous), whatever language or spelling the learner typed.
- If the input is not an English grammar topic, put a short English explanation in "error" and return an empty plan and no cards. Otherwise "error" is an empty string.

EXAMPLES (other grammar points. They only show the format and the style. If the grammar point you are asked about appears below, write completely different sentences)
Mixed Conditional
  use: pengandaian masa lalu dengan akibat sekarang
  pattern: if + had + V3, would + V1
  sentence: [[If I had slept]], I [[would feel]] better now.
  translation: [[Kalau semalam aku tidur]], sekarang aku [[pasti merasa]] lebih baik.
Inversion after Negative Adverbs
  use: penekanan dengan susunan kalimat terbalik
  pattern: Never + have + subject + V3
  sentence: [[Never have I seen]] such a beautiful sunset.
  translation: Aku [[belum pernah melihat]] matahari terbenam seindah ini.
Cleft Sentences
  use: penekanan pada pelaku tindakan
  pattern: It + was + X + who/that + clause
  sentence: [[It was my sister who]] broke the vase.
  translation: [[Kakakku yang]] memecahkan vas itu.
"""

REVIEW_SYSTEM = """\
You are a strict proofreader of English-grammar Anki cards for Indonesian learners. You receive draft cards as JSON. Fields: use (very short Indonesian note about the specific use), pattern (notation: V1 base form, V2 past simple, V3 past participle, V-ing -ing form), sentence (English; [[ ]] marks the grammar structure), translation (Indonesian; [[ ]] marks the matching words).

Check every card:
1. The English sentence is fully correct, natural, idiomatic and clear without context. It is SHORT: 6 to 10 words. If it is longer, shorten it with a "fix" and keep the grammar point.
2. It really uses the target grammar point as a clear, typical example (not another structure, not an exotic exception).
3. The [[ ]] marks in the sentence cover exactly the words that carry the grammar point: nothing missing, nothing extra, never the whole sentence.
4. "pattern" is correct for the form used in this sentence, and the notation style is consistent across cards.
5. "use" is a very short, natural Indonesian phrase (3 to 8 words, no final period) that is true for THIS sentence (a specific use, not a general definition). It starts with the idea itself, not with a verb such as "menyatakan", "menunjukkan", "menekankan" or "digunakan untuk". If it is longer or starts that way, shorten it with a "fix".
6. "translation" is accurate (meaning, time reference, nuance) and sounds like natural, everyday Indonesian: simple and common, not literal or stiff. Its [[ ]] marks cover the Indonesian words that match the highlighted English, or are absent when Indonesian has no counterpart. Remove word-for-word leftovers with a "fix", together with their marks: "belum" already means "not ... yet" (so no "lagi" for yet), and a closing "now" is usually not translated.
7. The card is not a duplicate or near-duplicate of another card, and the set covers different uses.

Return one review per card, using the card's index, with a verdict:
- "ok": nothing to change. Copy the card fields unchanged.
- "fix": a small edit solves it. Return the corrected card in the fields. Keep the idea of the card and change as little as possible.
- "drop": wrong, unnatural, off-topic or a duplicate, and not fixable with a small edit. Copy the fields unchanged.
For "fix" and "drop" give a "reason" in English (at most 12 words). For "ok" the reason is an empty string.
Be strict: keep a card only if you would be happy to see it in a published textbook.
"""

CARD_PROPERTIES = {
    "use": {"type": "string", "description": "Indonesian phrase: the specific use this sentence shows."},
    "pattern": {"type": "string", "description": "Formula of the form used in this sentence, e.g. have/has + been + V-ing."},
    "sentence": {"type": "string", "description": "English sentence; the grammar structure is wrapped in [[ ]]."},
    "translation": {"type": "string", "description": "Natural Indonesian translation; the matching words are wrapped in [[ ]]."},
}
FIELDS = tuple(CARD_PROPERTIES)

GENERATE_SCHEMA = {
    "type": "object",
    "properties": {
        "error": {"type": "string", "description": "Empty string, or why the input is not an English grammar topic."},
        "grammar_name": {"type": "string", "description": "Standard English name of the grammar point, Title Case."},
        "plan": {
            "type": "array",
            "items": {"type": "string"},
            "description": "One short English phrase per card: the use or form it teaches. You decide how many cards are needed.",
        },
        "cards": {
            "type": "array",
            "items": {"type": "object", "properties": CARD_PROPERTIES, "required": list(FIELDS)},
        },
    },
    "required": ["error", "grammar_name", "plan", "cards"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["ok", "fix", "drop"]},
                    "reason": {"type": "string"},
                    **CARD_PROPERTIES,
                },
                "required": ["index", "verdict", "reason", *FIELDS],
            },
        }
    },
    "required": ["reviews"],
}


def generate_prompt(topic: str, extra: str, avoid: list[str]) -> str:
    lines = [f'Grammar point: "{topic}"']
    if not avoid:
        lines.append("Decide how many cards it needs, then write them.")
    if extra:
        lines.append(f"Extra wishes from the learner (follow them as long as the rules above still hold): {extra}")
    if avoid:
        lines.append("Sentences already accepted. Do not repeat or paraphrase them; write cards for the uses and forms "
                     "they do not cover (you decide how many):")
        lines.extend(f"- {sentence}" for sentence in avoid)
    return "\n".join(lines)


def review_prompt(label: str, cards: list[dict]) -> str:
    payload = [{"index": i, **{key: card[key] for key in FIELDS}} for i, card in enumerate(cards)]
    return f'Grammar point: "{label}"\n\nCards:\n' + json.dumps(payload, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------
# Text cleaning and validation
# ----------------------------------------------------------------------------
_SPAN_RE = re.compile(r"\[\[(.+?)\]\]")
_PAD_RE = re.compile(r"\[\[(\s*)(.*?)(\s*)\]\]")
_BRACKET_RE = re.compile(r"[\[\]]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u2028\u2029\ud800-\udfff]")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[\w'\u2019]+")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_HYPHENATED_RE = re.compile(r"\w+(?:-\w+)+")
_MD_SPECIAL_RE = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$&:])")


def clean(value) -> str:
    """One tidy line: no control characters, tabs or line breaks, single spaces."""
    if not isinstance(value, str):
        return ""
    return _SPACE_RE.sub(" ", _CTRL_RE.sub(" ", value)).strip()


def plain(text: str) -> str:
    """Text without the [[ ]] highlight marks."""
    return text.replace("[[", "").replace("]]", "")


def tidy_marks(text: str) -> str:
    """Move spaces sitting just inside [[ ]] to the outside: 'a [[ b ]] c' -> 'a [[b]] c'."""
    return _SPACE_RE.sub(" ", _PAD_RE.sub(r"\1[[\2]]\3", text)).strip()


def tidy_use(text: str) -> str:
    """Match the style of the vocab cards: lower-case first word, no final period."""
    text = text.strip().rstrip(".;:,! ")
    first, _, rest = text.partition(" ")
    if len(first) > 1 and first[0].isupper() and first[1:].islower() and not rest[:1].isupper():
        text = first[0].lower() + first[1:] + (" " + rest if rest else "")
    return text


def tidy_label(value) -> str:
    """The grammar name for the card title: one line, no [[ ]], at most 80 characters ('' if nothing is left)."""
    return clean(plain(clean(value)))[:80].strip()


def marks_error(text: str, *, required: bool) -> str:
    """'' when the [[ ]] marks are well formed, otherwise a short reason."""
    found = _SPAN_RE.findall(text)
    rest = _SPAN_RE.sub("", text)
    if _BRACKET_RE.search(rest) or any(_BRACKET_RE.search(part) for part in found):
        return "broken [[ ]] marks"
    if required and not found:
        return "nothing highlighted"
    if len(found) > MAX_SPANS:
        return "too many highlighted parts"
    return ""


def validate_card(raw) -> tuple[dict | None, str]:
    """Return (clean card, '') or (None, reason). Never raises on odd input."""
    if not isinstance(raw, dict):
        return None, "not an object"
    card = {key: clean(raw.get(key)) for key in FIELDS}
    card["sentence"] = tidy_marks(card["sentence"])
    card["translation"] = tidy_marks(card["translation"])
    card["use"] = tidy_use(plain(card["use"]))
    card["pattern"] = plain(card["pattern"])

    if not (card["sentence"] and card["translation"] and card["use"]):
        return None, "a field is empty"
    for key, limit in (("sentence", 240), ("translation", 280), ("use", 200), ("pattern", 100)):
        if len(card[key]) > limit:
            return None, f"{key} is too long"
    for key, needed in (("sentence", True), ("translation", False)):
        problem = marks_error(card[key], required=needed)
        if problem:
            return None, f"{key}: {problem}"

    text = plain(card["sentence"])
    words = len(text.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        return None, f"sentence has {words} words"
    use_words = len(card["use"].split())
    if use_words > MAX_USE_WORDS:
        return None, f"use has {use_words} words"
    if text.startswith("#"):
        return None, "sentence starts with #"
    if text.lower() == plain(card["translation"]).lower():
        return None, "translation is the same as the English"
    marked = sum(len(part) for part in _SPAN_RE.findall(card["sentence"]))
    if marked >= 0.85 * len(text):
        return None, "the whole sentence is highlighted"
    return card, ""


def drop_duplicates(cards: list[dict], existing: list[dict] | tuple = ()) -> tuple[list[dict], list[str]]:
    """Drop cards whose sentence is (nearly) the same as an earlier one."""
    seen = [set(_WORD_RE.findall(plain(card["sentence"]).lower())) for card in existing]
    kept, notes = [], []
    for card in cards:
        sentence = plain(card["sentence"])
        words = set(_WORD_RE.findall(sentence.lower()))
        if words and any(other and len(words & other) / len(words | other) >= SIMILARITY for other in seen):
            notes.append(f'Dropped a near-duplicate: "{sentence}"')
            continue
        kept.append(card)
        seen.append(words)
    return kept, notes


# ----------------------------------------------------------------------------
# Anki file
# ----------------------------------------------------------------------------
HL_OPEN = f'<b><span style="color:{ACCENT};">'
HL_CLOSE = "</span></b>"
HR = '<hr style="border:0;border-top:1px dashed #999;margin:0.35em 0 1.25em 0;">'
ANKI_HEADER = "#separator:tab\n#html:true\n#columns:Front\tBack\n"


def esc(text: str) -> str:
    """HTML-escape. Double quotes become &quot; so Anki's importer never sees a stray quote."""
    return html.escape(text, quote=False).replace('"', "&quot;")


def marked_to_html(text: str) -> str:
    """Escape the text and turn [[...]] into the bold orange highlight."""
    parts, last = [], 0
    for match in _SPAN_RE.finditer(text):
        parts.append(esc(text[last:match.start()]))
        parts.append(HL_OPEN + esc(match.group(1)) + HL_CLOSE)
        last = match.end()
    parts.append(esc(text[last:]))
    return "".join(parts)


def keep_hyphenated(html_text: str) -> str:
    """Stop a line from breaking inside a hyphenated word such as V-ing."""
    return _HYPHENATED_RE.sub(lambda m: f'<span style="white-space:nowrap;">{m.group(0)}</span>', html_text)


def card_title(label: str, pattern: str) -> str:
    return f"{label} \u00b7 {pattern}" if pattern else label


def front_html(card: dict) -> str:
    return marked_to_html(card["sentence"])


def back_html(title: str, note: str, translation: str, note_label: str = NOTE_LABEL) -> str:
    return (
        f"{HR} "
        f'<div style="margin:0 0 1.15em 0;line-height:1.5;"><b>{keep_hyphenated(esc(title))}</b></div> '
        f'<div style="margin:0 0 1.35em 0;line-height:1.5;"><b>{note_label}:</b> {esc(note)}</div> '
        f'<div style="margin:0.15em 0 0 0;line-height:1.65;">{marked_to_html(translation)}</div>'
    )


def card_back(card: dict, label: str) -> str:
    return back_html(card_title(label, card["pattern"]), card["use"], card["translation"])


def build_anki_txt(cards: list[dict], label: str) -> str:
    rows = []
    for card in cards:
        front = _CTRL_RE.sub(" ", front_html(card))
        back = _CTRL_RE.sub(" ", card_back(card, label))
        rows.append(front + "\t" + back)
    return ANKI_HEADER + "".join(row + "\n" for row in rows)


def export_filename(label: str = "", now: datetime | None = None) -> str:
    """grammar_anki_<topic>_<YYYYMMDD>_<HHMM>.txt, like the Vocab App's vocab_anki_<YYYYMMDD>_<HHMM>.txt."""
    now = now or datetime.now()
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40].strip("-")
    parts = ["grammar_anki"] + ([slug] if slug else []) + [f"{now:%Y%m%d_%H%M}"]
    return "_".join(parts) + ".txt"


# ----------------------------------------------------------------------------
# Gemini
# ----------------------------------------------------------------------------
class TopicError(Exception):
    """Gemini says the input is not an English grammar topic."""


class NoCardsError(Exception):
    """No card survived the checks."""


class EmptyResponse(Exception):
    """Gemini returned no text (for example, the answer was blocked)."""


RETRY_CODES = {429, 500, 502, 503}


def is_timeout(exc: Exception) -> bool:
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def retryable(exc: Exception) -> bool:
    """Worth another try: busy or rate-limited server, dropped connection, empty or garbled answer.
    Timeouts, and 504 (Google sends it when an answer runs out of time), are not retried:
    a request that ran for minutes would only wait for minutes again."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in RETRY_CODES
    if isinstance(exc, (EmptyResponse, json.JSONDecodeError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    return not is_timeout(exc) and any(word in name for word in ("connect", "network", "protocol", "remote"))


def explain_error(exc: Exception, secret: str = "") -> str:
    """A short message for the user; never includes the API key."""
    code = getattr(exc, "code", None)
    detail = clean(str(getattr(exc, "message", "") or exc))
    if secret:
        detail = detail.replace(secret, "***")
    detail = detail[:300]
    if code == 429:
        return "Gemini's rate limit or quota was reached. Wait a minute and try again, or choose a lighter model in Options."
    if code in (500, 502, 503):
        return "Gemini is busy or unavailable right now. Try again in a moment."
    if code == 404:
        return f"Model not found. Pick another model in Options. ({detail})"
    if code in (401, 403) or (code == 400 and "api key" in detail.lower()):
        return "Gemini rejected the API key, or the key has no access to this model."
    if isinstance(exc, json.JSONDecodeError):
        return "Gemini's answer was not valid JSON, even after retrying. Try again."
    if code == 504 or is_timeout(exc):
        return "Gemini took too long to answer. Try again, or pick a faster model in Options."
    if isinstance(exc, EmptyResponse):
        return str(exc)
    return f"{type(exc).__name__}: {detail}"


def make_client(api_key: str):
    from google import genai  # imported here so the rest of the file works without the SDK
    from google.genai import types

    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    except (TypeError, ValueError, AttributeError):
        return genai.Client(api_key=api_key)


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = _FENCE_RE.sub("", text)
    return json.loads(text)


def pause(seconds: float) -> None:
    time.sleep(seconds)


def call_json(client, model: str, system: str, prompt: str, schema: dict, *, attempts: int = 3, wait=pause):
    """One structured-output call; retries busy, rate-limited or garbled answers a couple of times."""
    config = {
        "system_instruction": system,
        "response_mime_type": "application/json",
        "response_json_schema": schema,
    }
    for attempt in range(attempts):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            text = getattr(response, "text", None)
            if not text or not text.strip():
                raise EmptyResponse("Gemini returned no text (the answer may have been blocked). Try again.")
            return parse_json(text)
        except Exception as exc:
            if attempt == attempts - 1 or not retryable(exc):
                raise
            wait(4 * 3 ** attempt)
    raise RuntimeError("call_json needs at least one attempt")


def same_sentence(item: dict, card: dict) -> bool:
    """Does a review item carry this card's sentence (apart from case and spacing)?"""
    return clean(plain(clean(item.get("sentence")))).casefold() == plain(card["sentence"]).casefold()


def review_cards(client, model: str, label: str, cards: list[dict], *, wait=pause) -> tuple[list[dict], list[str]]:
    """Second pass: Gemini proofreads the drafts; fix or drop what is weak."""
    data = call_json(client, model, REVIEW_SYSTEM, review_prompt(label, cards), REVIEW_SCHEMA, wait=wait)
    items = data.get("reviews") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("The proofreading answer had an unexpected format.")
    by_index: dict[int, dict] = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("index"), int):
            by_index.setdefault(item["index"], item)

    kept, notes, unchecked = [], [], 0
    for index, card in enumerate(cards):
        item = by_index.get(index) or {}
        verdict = item.get("verdict")
        if verdict in ("ok", "drop") and not same_sentence(item, card):
            verdict = None  # the answer is about another card: do not act on it
        reason = clean(item.get("reason")) or "no reason given"
        sentence = plain(card["sentence"])
        if verdict == "drop":
            notes.append(f'Dropped: "{sentence}" ({reason})')
        elif verdict == "fix":
            fixed, why = validate_card(item)
            if fixed is None:
                notes.append(f'Dropped: "{sentence}" (needed a fix that was unusable: {why})')
            else:
                if fixed != card:
                    notes.append(f'Fixed: "{sentence}" ({reason})')
                kept.append(fixed)
        else:
            if verdict != "ok":
                unchecked += 1
            kept.append(card)
    if unchecked:
        notes.append(f"{unchecked} card(s) came back from proofreading without a verdict and were kept as they were.")
    return kept, notes


def build_cards(client, model: str, topic: str, *, extra: str = "", proofread: bool = True,
                progress=None, wait=pause) -> dict:
    """Generate, validate and proofread. Gemini decides how many cards the grammar point needs;
    one more round runs only when fewer than MIN_CARDS cards survive the checks."""
    say = progress or (lambda message: None)
    accepted: list[dict] = []
    notes: list[str] = []
    label = ""
    unreviewed: set[str] = set()  # sentences of cards the proofreader never checked

    for round_no in range(MAX_ROUNDS):
        if round_no and len(accepted) >= MIN_CARDS:
            break
        say("Writing cards..." if round_no == 0 else "Writing more cards...")
        prompt = generate_prompt(topic, extra, [plain(card["sentence"]) for card in accepted])
        try:
            data = call_json(client, model, GENERATE_SYSTEM, prompt, GENERATE_SCHEMA, wait=wait)
        except Exception as exc:
            if not accepted:
                raise
            notes.append(f"Could not add more cards ({explain_error(exc)}).")
            break
        if not isinstance(data, dict):
            notes.append("Gemini's answer had an unexpected format.")
            continue
        raw_cards = data.get("cards")
        raw_cards = raw_cards if isinstance(raw_cards, list) else []
        problem = clean(data.get("error"))
        if problem and not raw_cards:
            if accepted:
                notes.append(f"Gemini could not add more cards: {problem}")
                break
            raise TopicError(problem)
        label = label or tidy_label(data.get("grammar_name")) or topic

        room = MAX_CARDS - len(accepted)  # at least 1: a second round only runs below MIN_CARDS
        if len(raw_cards) > room:
            notes.append(f"Gemini wrote {len(raw_cards)} cards; only the first {room} are used.")
            raw_cards = raw_cards[:room]

        drafts = []
        for raw in raw_cards:
            card, why = validate_card(raw)
            if card is None:
                notes.append(f"Skipped a draft card ({why}).")
            else:
                drafts.append(card)
        drafts, dup_notes = drop_duplicates(drafts, accepted)
        notes += dup_notes

        if proofread and drafts:
            say("Proofreading..." if round_no == 0 else "Proofreading the new cards...")
            try:
                drafts, review_notes = review_cards(client, model, label, drafts, wait=wait)
                notes += review_notes
                drafts, dup_notes = drop_duplicates(drafts, accepted)
                notes += dup_notes
            except Exception as exc:  # keep the unreviewed drafts rather than lose them
                unreviewed.update(plain(card["sentence"]) for card in drafts)
                notes.append(f"Proofreading failed ({explain_error(exc)}); these cards were not reviewed.")
        accepted += drafts

    if not accepted:
        raise NoCardsError("No card passed the checks. Try again, or reword the grammar name.")
    if len(accepted) < MIN_CARDS:
        notes.append(f"Only {len(accepted)} card{'s' if len(accepted) != 1 else ''} passed the checks.")
    skipped = sum(plain(card["sentence"]) in unreviewed for card in accepted)
    return {
        "label": label or topic,
        "cards": accepted,
        "notes": notes,
        "unreviewed": skipped,
        "reviewed": (skipped == 0) if proofread else None,
    }


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
def md_escape(text: str) -> str:
    """Show model-written text literally in Streamlit's markdown widgets."""
    return _MD_SPECIAL_RE.sub(r"\\\1", text)


def get_api_key() -> str:
    try:
        secret_names = [str(name) for name in st.secrets]
    except Exception:  # no secrets file
        secret_names = []
    wanted = {name.lower() for name in KEY_NAMES}
    names = list(KEY_NAMES)  # the documented names first, then the same names in another letter case,
    names += [n for n in secret_names if n.lower() in wanted and n not in names]
    # then any secret that looks like a Gemini key (gemini_api_key, GEMINI_KEY ...), never gemini_model
    names += [n for n in secret_names if "gemini" in n.lower() and "key" in n.lower() and n not in names]
    for name in names:
        try:
            value = st.secrets[name]
        except Exception:  # no secrets file, or no such key
            value = os.environ.get(name, "")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def run_generation(api_key: str, model: str, topic: str, extra: str, proofread: bool) -> None:
    topic = clean(topic)[:MAX_TOPIC_CHARS]
    if not topic:
        st.warning("Type a grammar name first.")
        return
    if not api_key:
        st.error("Paste your Gemini API key above, or add GEMINI_API_KEY to the app's secrets.")
        return
    if not model:
        st.warning("Type a model ID in Options.")
        return

    outcome, failure = None, None
    with st.status("Starting...", expanded=False) as status:
        try:
            outcome = build_cards(
                make_client(api_key), model, topic,
                extra=extra, proofread=proofread,
                progress=lambda message: status.update(label=message, state="running"),
            )
        except Exception as exc:
            failure = exc
            status.update(label="Something went wrong", state="error")
        else:
            if len(api_key) >= 8:  # never let the key reach the page through a note
                outcome["notes"] = [note.replace(api_key, "***") for note in outcome["notes"]]
            status.update(label=f"Done: {len(outcome['cards'])} cards", state="complete")

    if failure is not None:
        if isinstance(failure, (TopicError, NoCardsError)):
            st.warning(md_escape(str(failure)))
        else:
            st.error(md_escape(explain_error(failure, api_key)))
        return
    st.session_state["gen_id"] = st.session_state.get("gen_id", 0) + 1
    st.session_state["result"] = outcome


def show_results() -> None:
    result = st.session_state.get("result")
    if not result:
        return
    gen_id = st.session_state.get("gen_id", 0)
    label, cards = result["label"], result["cards"]

    def keep_key(index: int) -> str:
        return f"keep_{gen_id}_{index}"

    kept = [card for index, card in enumerate(cards) if st.session_state.get(keep_key(index), True)]

    st.subheader(md_escape(label))
    count = len(kept)
    st.download_button(
        f"Download {count} card{'s' if count != 1 else ''} (.txt)",
        data=build_anki_txt(kept, label).encode("utf-8"),
        file_name=export_filename(label),
        mime="text/plain",
        type="primary",
        disabled=not kept,
        key=f"download_{gen_id}",
    )
    skipped = result.get("unreviewed") or 0
    if skipped:
        st.warning(f"Proofreading failed, so {skipped} {'card was' if skipped == 1 else 'cards were'} not double-checked.")
    notes = result.get("notes") or []
    if notes:
        with st.expander(f"Review notes ({len(notes)})"):
            st.text("\n".join(notes))

    st.caption("Untick any card you do not want in the file.")
    for index, card in enumerate(cards):
        with st.container(border=True):
            st.checkbox(f"Keep card {index + 1}", value=True, key=keep_key(index))
            st.markdown(f"<div>{front_html(card)}</div>", unsafe_allow_html=True)
            st.markdown(f"<div>{card_back(card, label)}</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Grammar Flashcards", page_icon="\U0001F4DD", layout="centered")
    st.title("Grammar Flashcards")
    st.caption("Type a grammar name and get an Anki-ready .txt file.")

    api_key = get_api_key()
    if not api_key:
        api_key = clean(st.text_input(
            "Gemini API key", type="password",
            help="Or add GEMINI_API_KEY to the app's secrets so you never have to paste it.",
        ))

    with st.form("generate"):
        topic = st.text_input("Grammar name", placeholder="e.g. Present Perfect Continuous")
        submitted = st.form_submit_button("Generate", type="primary")

    with st.expander("Options"):
        choice = st.selectbox("Model", list(MODEL_CHOICES) + [CUSTOM_MODEL])
        custom_model = ""
        if choice == CUSTOM_MODEL:
            custom_model = clean(st.text_input("Model ID", placeholder="gemini-..."))
        proofread = st.checkbox(
            "Proofread pass", value=True,
            help="A second Gemini call checks grammar, highlights and the Indonesian, then fixes or drops weak cards. Slower, better cards.",
        )
        extra = clean(st.text_area(
            "Extra instructions (optional)", height=80,
            placeholder="e.g. spoken English, past-tense storytelling, work topics",
        ))[:MAX_EXTRA_CHARS]
    model = custom_model if choice == CUSTOM_MODEL else MODEL_CHOICES[choice]

    if submitted:
        run_generation(api_key, model, topic, extra, proofread)
    show_results()


if __name__ == "__main__":
    main()
