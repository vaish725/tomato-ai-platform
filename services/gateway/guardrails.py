"""PII redaction, blocked topics and JSON output validation."""
import json
import re

from jsonschema.exceptions import best_match
from jsonschema.validators import validator_for
from referencing import Registry

# Order matters: emails first, since their local part can contain digits
PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PAN", re.compile(r"(?<!\w)[A-Za-z]{5}\d{4}[A-Za-z](?!\w)")),
    # Indian mobile numbers, with optional +91, 91 or 0 prefix
    ("PHONE", re.compile(
        r"(?<!\w)(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\w)")),
    ("AADHAAR", re.compile(r"(?<!\w)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\w)")),
]


# For matching only: Devanagari digits become ASCII and other Devanagari a
# space, one character each, so match positions still fit the original text
HINDI = {code: " " for code in range(0x900, 0x980)}
HINDI.update({0x966 + n: str(n) for n in range(10)})

# Numbers typed out as Hindi words, ten or more in a row
WORDS = ("शून्य|एक|दो|तीन|चार|पांच|पाँच|छह|छः|छे|सात|आठ|नौ")
SPOKEN = re.compile(rf"(?<![\u0900-\u097F])(?:(?:{WORDS})[ ,-]+){{9,}}"
                    rf"(?:{WORDS})(?![\u0900-\u097F])")
# Up to three words between "my name is" and "hai", in either script
NAME = re.compile(
    r"(मेरा नाम |(?i:\bmera na+m ))(?!क्या|kya)"
    r"[^\s।.,!?]+(?: [^\s।.,!?]+){0,2}?"
    r"(?= (?:है|हैं|(?i:hai))(?![\w\u0900-\u097F]))")


def redact_text(text: str) -> str:
    text = NAME.sub(r"\1[NAME]", text)
    text = SPOKEN.sub(lambda m: "[AADHAAR]" if len(
        re.findall(WORDS, m[0])) == 12 else "[PHONE]", text)
    plain = text.translate(HINDI)
    for label, pattern in PII:
        mask = f"[{label}]"
        # Right to left, so earlier positions stay valid
        for match in reversed(list(pattern.finditer(plain))):
            start, end = match.span()
            text = text[:start] + mask + text[end:]
            plain = plain[:start] + mask + plain[end:]
    return text


def redact(value):
    """Mask PII in every string of a JSON value."""
    if isinstance(value, str):
        if value.startswith("data:"):  # base64 attachments are not text
            return value
        return redact_text(value)
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    return value


def redact_body(body: dict) -> dict:
    """Redact the fields that carry user data; settings stay untouched."""
    return {k: redact(v) if k in ("messages", "user", "metadata") else v
            for k, v in body.items()}


def blocked_topic(messages: list, topics: list[str]) -> str | None:
    """First blocked topic mentioned by the user, matched as whole words."""
    texts = []
    for message in messages:
        if message.get("role") != "user":
            continue  # a system prompt may name topics in order to forbid them
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts += [part.get("text") or "" for part in content]
    text = "\n".join(texts)
    for topic in topics:
        if re.search(rf"(?<!\w){re.escape(topic)}s?(?!\w)", text, re.I):
            return topic
    return None


def output_validator(body: dict):
    """Validator for the requested response_format, or None."""
    wanted = body.get("response_format") or {}
    if wanted.get("type") == "json_object":
        schema = {"type": "object"}
    elif wanted.get("type") == "json_schema":
        schema = (wanted.get("json_schema") or {}).get("schema")
    else:
        return None
    if not isinstance(schema, dict):
        raise ValueError("json_schema.schema must be an object")
    cls = validator_for(schema)
    cls.check_schema(schema)
    # Empty registry: a client schema must not make the gateway fetch URLs
    return cls(schema, registry=Registry())


def violation(validator, message: dict) -> str | None:
    """Why a reply breaks the schema, or None when it is acceptable."""
    if message.get("tool_calls"):
        return None  # the model is calling a tool, not answering yet
    try:
        value = json.loads(message.get("content") or "")
    except ValueError:
        return "the reply is not valid JSON"
    error = best_match(validator.iter_errors(value))
    return f"{error.json_path}: {error.message}" if error else None


def repair_body(body: dict, content: str, problem: str) -> dict:
    """Same request plus the bad answer and what was wrong with it."""
    return {**body, "messages": body["messages"] + [
        {"role": "assistant", "content": content},
        {"role": "user", "content": (
            f"That reply was rejected: {problem[:500]}. Reply again with only "
            "JSON that matches the required schema.")},
    ]}


def add_usage_blocks(a: dict, b: dict) -> dict:
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {k: (a.get(k) or 0) + (b.get(k) or 0) for k in keys}


def as_sse(completion: dict, include_usage: bool):
    """Replay a validated completion as a stream for stream=true callers."""
    base = {k: completion.get(k) for k in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    events = []
    for choice in completion["choices"]:
        delta = dict(choice["message"])
        if delta.get("tool_calls"):
            delta["tool_calls"] = [{**call, "index": i} for i, call
                                   in enumerate(delta["tool_calls"])]
        index = choice.get("index", 0)
        events.append({**base, "choices": [
            {"index": index, "delta": delta, "finish_reason": None}]})
        events.append({**base, "choices": [
            {"index": index, "delta": {},
             "finish_reason": choice.get("finish_reason") or "stop"}]})
    if include_usage:
        events.append({**base, "choices": [], "usage": completion["usage"]})
    for event in events:
        yield f"data: {json.dumps(event)}\n\n"
    yield "data: [DONE]\n\n"
