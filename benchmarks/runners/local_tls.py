"""Generate an ephemeral, non-production trust chain for the isolated mock."""

import argparse
import shutil
import subprocess
from pathlib import Path


def generate(directory: Path, openssl: str | None = None):
    executable = openssl or shutil.which("openssl")
    if executable is None:
        git = Path("C:/Program Files/Git/usr/bin/openssl.exe")
        if not git.is_file():
            raise RuntimeError(
                "OpenSSL must be installed to generate a test certificate"
            )
        executable = str(git)
    directory.mkdir(parents=True, exist_ok=True)
    # Explicit config avoids selecting an unrelated system or user OpenSSL config.
    config = directory / "openssl.cnf"
    config.write_text("[req]\ndistinguished_name = cn\n[cn]\n", encoding="ascii")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            executable,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "2",
            "-subj",
            "/CN=mock-provider",
            "-config",
            str(config),
            "-addext",
            "subjectAltName=DNS:mock-provider,IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--openssl")
    args = parser.parse_args()
    generate(args.directory, args.openssl)
