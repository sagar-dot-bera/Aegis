"""Deterministic privacy evidence with narrow structured-field recognizers."""

import asyncio
import re
from concurrent.futures import Executor

from aegis.domain.contracts import EntitySpan

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)
_SPACED_EMAIL = re.compile(
    r"(?<![\w.+-])[\w.+-]+[ \t]{0,3}@[ \t]{0,3}[\w-]+(?:[ \t]{0,3}\.[ \t]{0,3}[\w-]+)+"
)
_FIELD_EMAIL = re.compile(
    r"""(?ix)\b(?:e-?mail(?:_address)?|mailbox)["']?[^\S\r\n]*[:=][^\S\r\n]*["']?
        (?P<value>[\w.+-]+[ \t]{1,3}[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"""
)
_CREDENTIAL = re.compile(
    r"""(?ix)\b(?P<field>(?:[a-z][a-z0-9]*[_-]){0,12}
        (?:api[_-]?key|password|passwd|pwd|client[_-]?secret|secret|
           access[_-]?token|refresh[_-]?token|auth[_-]?token|token))
        ["']?[^\S\r\n]*[:=][^\S\r\n]*
        (?:"{3}(?P<triple_double>[\s\S]{1,8192}?)"{3}
          |'{3}(?P<triple_single>[\s\S]{1,8192}?)'{3}
          |"(?P<double>(?:\\[^\r\n]|[^"\\\r\n])+)"
          |'(?P<single>(?:\\[^\r\n]|[^'\\\r\n])+)'
          |["']?(?P<bare>[^"' \t\r\n,;}\]]+))"""
)
_CREDENTIAL_VALUES = ("triple_double", "triple_single", "double", "single", "bare")
_AUTH = re.compile(
    r"(?i)\b(?:authorization[\"']?[ \t]*[:=][ \t]*[\"']?(?:bearer|basic)|bearer)[ \t]+"
    r"(?P<value>[a-z0-9._~+/-]{4,}={0,2})(?![\w._~+/-])"
)
_PROVIDER = re.compile(
    r"(?<![\w-])(?:(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}|"
    r"sk-proj-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})(?![\w-])"
)
_PEM = re.compile(
    r"(?m)^-----BEGIN (?P<kind>(?:ENCRYPTED |RSA |EC |OPENSSH )?PRIVATE KEY)-----\r?\n"
    r"(?:[A-Za-z0-9+/=]{1,256}[ \t]*\r?\n){1,128}-----END (?P=kind)-----"
)
_SEPARATORS = " \t\u00a0\u2007\u202f\u2010\u2011\u2012\u2013\u2212-"
_ESCAPED_SEPARATORS = re.escape(_SEPARATORS)
_CARD = re.compile(rf"(?<![\w])\d(?:[{_ESCAPED_SEPARATORS}]?\d){{12,18}}(?!\w)")
_PHONE = re.compile(
    rf"(?<![\w(])(?:\+|\()?\d[\d{_ESCAPED_SEPARATORS}().]{{6,31}}\d(?!\w)"
)
_DATE = re.compile(
    r"(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{4})(?=$|[ \t])"
)
_IDENTIFIER = re.compile(
    r"(?i)\b(?:order|invoice|ticket|tracking|job|build|record|item|product|account)"
    r"(?:[ _-]?(?:id|number|no\.?))?[\"']?[ \t]*[:=#][ \t]*[\"']?$"
)
_NAME_FIELD = re.compile(
    r"""(?ix)\b(?:(?:full|legal|contact|guest|customer|recipient|employee|patient)[ _-]+)?name
        ["']?[ \t]*[:=][ \t]*(?:"(?P<quoted>[^"\r\n]+)"|'(?P<single>[^'\r\n]+)'|
        (?P<plain>[^,;.!?\r\n}{]+))"""
)
_NAME = re.compile(r"[^\W\d_]+(?:[-'’ ][^\W\d_]+){0,5}", re.UNICODE)
_ADDRESS = re.compile(
    r"(?i)(?<![\w])\d{1,6}[ \t]+(?:[^\W\d_][\w’'-]*[ \t]+){1,6}"
    r"(?:street|st|road|rd|avenue|ave|boulevard|blvd|crescent|lane|ln|drive|dr|court|ct|way|terrace|place)\b"
    r"(?:[.,]?[ \t]+(?:apartment|apt|suite|unit)[ \t#]+[\w-]{1,10}\b)?"
)


def _valid_card(value: str) -> bool:
    digits = [int(char) for char in value if char.isdecimal()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _credential_kind(field: str) -> str:
    name = field.lower().replace("-", "_").replace("_", "")
    if name.endswith("apikey"):
        return "API_KEY"
    if name.endswith(("password", "passwd", "pwd")):
        return "PASSWORD"
    if name.endswith("token"):
        return "TOKEN"
    return "SECRET"


def _labeled_identifier(text: str, start: int) -> bool:
    return _IDENTIFIER.search(text[max(0, start - 50) : start]) is not None


def _adjacent_digit(text: str, position: int, step: int) -> bool:
    """Reject a partial match inside a longer numeric sequence."""
    boundary = position + step
    return (
        0 <= boundary < len(text)
        and text[position] in _SEPARATORS
        and text[boundary].isdecimal()
    )


class PatternDetector:
    def __init__(
        self,
        terms: tuple[str, ...] = (),
        threshold: float = 0.0,
        executor: Executor | None = None,
        *,
        additional: bool = True,
    ) -> None:
        if not 0 <= threshold <= 1 or any(not term for term in terms):
            raise ValueError("Invalid detection configuration")
        self._executor = executor
        self._additional = additional
        self._terms = tuple(
            re.compile(re.escape(term), re.IGNORECASE) for term in terms
        )

    async def detect(self, text: str) -> tuple[EntitySpan, ...]:
        if self._executor is not None:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, self._detect, text
            )
        return self._detect(text)

    def _detect(self, text: str) -> tuple[EntitySpan, ...]:
        return self.scan(text)

    def scan(self, text: str) -> tuple[EntitySpan, ...]:
        spans = [
            EntitySpan(match.start(), match.end(), "EMAIL", 1.0)
            for match in _EMAIL.finditer(text)
        ]
        for term in self._terms:
            spans.extend(
                EntitySpan(match.start(), match.end(), "CONFIDENTIAL", 1.0)
                for match in term.finditer(text)
            )
        for match in _CREDENTIAL.finditer(text):
            group = next(
                group for group in _CREDENTIAL_VALUES if match[group] is not None
            )
            kind = _credential_kind(match["field"])
            spans.append(EntitySpan(*match.span(group), kind, 1.0))
        for match in _CARD.finditer(text):
            start, end = match.span()
            if (
                not _adjacent_digit(text, start - 1, -1)
                and not _adjacent_digit(text, end, 1)
                and _valid_card(match.group())
            ):
                spans.append(EntitySpan(start, end, "PAYMENT_CARD", 1.0))
        for match in _PHONE.finditer(text):
            value = match.group()
            if (
                8 <= sum(char.isdecimal() for char in value) <= 15
                and not _DATE.match(value)
                and not _labeled_identifier(text, match.start())
                and not _adjacent_digit(text, match.start() - 1, -1)
                and not _adjacent_digit(text, match.end(), 1)
            ):
                spans.append(EntitySpan(match.start(), match.end(), "PHONE", 1.0))
        if self._additional:
            spans.extend(self._contextual(text))
        return tuple(spans)

    @staticmethod
    def _contextual(text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        for kind, pattern, group in (
            ("EMAIL", _SPACED_EMAIL, 0),
            ("EMAIL", _FIELD_EMAIL, "value"),
            ("TOKEN", _AUTH, "value"),
            ("API_KEY", _PROVIDER, 0),
            ("SECRET", _PEM, 0),
            ("STREET_ADDRESS", _ADDRESS, 0),
        ):
            spans.extend(
                EntitySpan(*match.span(group), kind, 1.0)
                for match in pattern.finditer(text)
            )
        for match in _NAME_FIELD.finditer(text):
            group = next(
                group
                for group in ("quoted", "single", "plain")
                if match[group] is not None
            )
            value = match[group].rstrip()
            if _NAME.fullmatch(value):
                spans.append(
                    EntitySpan(
                        match.start(group),
                        match.start(group) + len(value),
                        "PERSON",
                        1.0,
                    )
                )
        return spans
