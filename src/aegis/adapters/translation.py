"""Small, allowlisted declarative extraction engine. Rules never come from requests."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MISSING = object()
_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "list": (list,),
    "object": (dict,),
}


def _choice(value: Any, choices: dict[str, str]) -> Any:
    if not isinstance(value, str) or value not in choices:
        raise ValueError("Unsupported mapped value")
    return choices[value]


def _choices(value: Any, choices: dict[str, str]) -> list[Any]:
    return [_choice(item, choices) for item in value]


_HANDLERS: Mapping[str, Callable[[Any, dict[str, str]], Any]] = {
    "enum": _choice,
    "enum_list": _choices,
}


@dataclass(frozen=True, slots=True)
class FieldMapping:
    path: tuple[str, ...]
    types: tuple[type, ...]
    required: bool
    nullable: bool
    default: Any
    handler: str | None
    values: dict[str, str]

    def read(self, source: dict[str, Any]) -> Any:
        value: Any = source
        for segment in self.path:
            if not isinstance(value, dict):
                raise TypeError("Expected object at mapped path")
            value = value.get(segment, _MISSING)
            if value is _MISSING:
                break
        if value is _MISSING:
            if self.required:
                raise ValueError("Missing required field")
            return self.default
        if value is None and self.nullable:
            return None
        if type(value) not in self.types:
            raise ValueError("Invalid mapped field type")
        return _HANDLERS[self.handler](value, self.values) if self.handler else value


class MappingEngine:
    def __init__(self, fields: dict[str, Any]) -> None:
        compiled: dict[str, FieldMapping] = {}
        paths: set[tuple[str, ...]] = set()
        for name, field in fields.items():
            if not isinstance(field, dict) or set(field) - {
                "path",
                "type",
                "required",
                "nullable",
                "default",
                "handler",
                "values",
            }:
                raise ValueError("Unknown mapping directive")
            source = field.get("path")
            kind = field.get("type")
            handler = field.get("handler")
            values = field.get("values", {})
            required = field.get("required", False)
            nullable = field.get("nullable", False)
            default = field.get("default", _MISSING)
            if (
                not isinstance(source, str)
                or not isinstance(kind, str)
                or kind not in _TYPES
                or type(required) is not bool
                or type(nullable) is not bool
                or handler is not None
                and (not isinstance(handler, str) or handler not in _HANDLERS)
                or not isinstance(values, dict)
                or bool(values) != bool(handler)
                or any(
                    not isinstance(key, str) or not isinstance(value, str)
                    for key, value in values.items()
                )
                or handler == "enum"
                and kind != "string"
                or handler == "enum_list"
                and kind != "list"
                or default is not _MISSING
                and (
                    required
                    or type(default) not in _TYPES[kind]
                    or kind in {"list", "object"}
                )
            ):
                raise ValueError("Invalid mapping type, default, or handler")
            path = tuple(source.split("."))
            if any(not segment.isidentifier() for segment in path) or any(
                path[: len(other)] == other or other[: len(path)] == path
                for other in paths
            ):
                raise ValueError("Invalid or ambiguous mapping path")
            paths.add(path)
            if handler and default is not _MISSING:
                default = _HANDLERS[handler](default, values)
            compiled[name] = FieldMapping(
                path, _TYPES[kind], required, nullable, default, handler, values.copy()
            )
        self.fields = compiled

    def extract(
        self, source: dict[str, Any], *, reject_unknown: bool = False
    ) -> dict[str, Any]:
        if reject_unknown:
            self._check_paths(
                source, tuple(field.path for field in self.fields.values())
            )
        result = {}
        for name, field in self.fields.items():
            value = field.read(source)
            if value is not _MISSING:
                result[name] = value
        return result

    @staticmethod
    def _check_paths(
        source: dict[str, Any], paths: tuple[tuple[str, ...], ...]
    ) -> None:
        for key, value in source.items():
            children = tuple(path[1:] for path in paths if path[0] == key)
            if not children:
                raise ValueError("Unknown mapped field")
            if isinstance(value, dict) and () not in children:
                MappingEngine._check_paths(value, children)


def load_mappings() -> dict[str, MappingEngine]:
    path = Path(__file__).with_name("protocol_mappings.toml")
    with path.open("rb") as mapping_file:
        sections = tomllib.load(mapping_file)
    expected = {
        "openai": {
            "temperature": ("temperature", "number", False, True),
            "top_p": ("top_p", "number", False, True),
        },
        "anthropic": {
            "max_output_tokens": ("max_tokens", "integer", True, False),
            "temperature": ("temperature", "number", False, False),
            "top_p": ("top_p", "number", False, False),
            "stop_sequences": ("stop_sequences", "list", False, False),
        },
        "gemini": {
            "max_output_tokens": (
                "generationConfig.maxOutputTokens",
                "integer",
                False,
                False,
            ),
            "temperature": ("generationConfig.temperature", "number", False, False),
            "top_p": ("generationConfig.topP", "number", False, False),
            "stop_sequences": ("generationConfig.stopSequences", "list", False, False),
        },
    }
    if set(sections) != {*expected, "gemini_roles"}:
        raise ValueError("Missing or unknown protocol mapping section")
    engines = {
        protocol: MappingEngine(mapping) for protocol, mapping in sections.items()
    }
    for protocol, definition in expected.items():
        if {
            key: (".".join(rule.path), rule.types, rule.required, rule.nullable)
            for key, rule in engines[protocol].fields.items()
            if rule.default is _MISSING and rule.handler is None
        } != {
            key: (path, _TYPES[kind], required, nullable)
            for key, (path, kind, required, nullable) in definition.items()
        } or len(engines[protocol].fields) != len(definition):
            raise ValueError("Protocol mapping does not cover its validated fields")
    roles = {
        "role": FieldMapping(
            ("role",),
            (str,),
            False,
            False,
            "user",
            "enum",
            {"user": "user", "model": "assistant"},
        )
    }
    if engines["gemini_roles"].fields != roles:
        raise ValueError("Gemini mapping does not preserve message roles")
    return engines
