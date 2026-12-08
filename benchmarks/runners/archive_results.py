"""Archive only the expected validation outputs and checksum their exact bytes."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

RESULTS = (
    "privacy.json",
    "classifier.json",
    "concurrency-2-1.json",
    "concurrency-2-2.json",
    "concurrency-2-4.json",
    "concurrency-4-1.json",
    "concurrency-4-2.json",
    "gateway.json",
    "docker.json",
    "tests.xml",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    measurements = {name: (args.results / name).read_bytes() for name in RESULTS}
    # Keep test names, timings and outcomes, but omit the CI/workstation hostname.
    suite = ET.fromstring(measurements["tests.xml"])
    for element in suite.iter("testsuite"):
        element.attrib.pop("hostname", None)
    measurements["tests.xml"] = ET.tostring(
        suite, encoding="utf-8", xml_declaration=True
    )
    checksums = {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in measurements.items()
    }
    with ZipFile(args.results / "measurements.zip", "w") as archive:
        for name, payload in measurements.items():
            archive.writestr(
                ZipInfo(name), payload, compress_type=ZIP_DEFLATED, compresslevel=9
            )
        archive.writestr(ZipInfo("SHA256.json"), json.dumps(checksums, indent=2) + "\n")


if __name__ == "__main__":
    main()
