"""Validation of local model metadata and artifact integrity."""

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    adapter: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    tokenizer: str = Field(min_length=1)
    model: str = Field(min_length=1)
    artifacts: dict[str, str]
    labels: dict[str, str] = Field(min_length=1)
    inputs: tuple[str, ...] = Field(min_length=1)
    outputs: tuple[str, ...] = Field(min_length=1)
    context_limit: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_artifacts(self) -> "ModelManifest":
        if self.model not in self.artifacts or self.tokenizer not in self.artifacts:
            raise ValueError("Model and tokenizer must be pinned artifacts")
        for name, digest in self.artifacts.items():
            path = Path(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                raise ValueError("Invalid artifact path or digest")
        return self

    def verify(self, root: Path, expected_adapter: str) -> None:
        if self.adapter != expected_adapter:
            raise ValueError("Manifest adapter does not match configuration")
        resolved_root = root.resolve()
        for name, expected in self.artifacts.items():
            path = (root / name).resolve()
            if not path.is_relative_to(resolved_root):
                raise ValueError("Artifact escapes model directory")
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError("Model artifact checksum mismatch")


def load_manifest(path: Path, root: Path, expected_adapter: str) -> ModelManifest:
    manifest = ModelManifest.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )
    manifest.verify(root, expected_adapter)
    return manifest
