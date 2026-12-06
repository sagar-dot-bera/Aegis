"""Download and verify the pinned Horizon model artifacts for local use."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

from aegis.adapters.horizon import CHECKSUMS, REVISION
from aegis.adapters.tamarillo import CHECKSUMS as ROUTER_CHECKSUMS
from aegis.adapters.tamarillo import REVISION as ROUTER_REVISION

for repository, revision, checksums, target in (
    ("Horizon-Labs/pii-redactor-small", REVISION, CHECKSUMS, Path("models/horizon")),
    (
        "Tamarillo/prompt-complexity-router-tiny-en",
        ROUTER_REVISION,
        ROUTER_CHECKSUMS,
        Path("models/tamarillo"),
    ),
):
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in checksums.items():
        remote = f"onnx/{name}" if name.endswith(".onnx") else name
        url = f"https://huggingface.co/{repository}/resolve/{revision}/{remote}"
        path = target / name
        temporary = path.with_suffix(path.suffix + ".download")
        digest = hashlib.sha256()
        try:
            with urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
