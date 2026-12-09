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
PHASE15_RESULTS = (
    "baseline-gateway",
    "baseline-privacy",
    "baseline-mixed",
    "privacy-original",
    "privacy-improved",
    "profile-baseline",
    "profile-improved",
    "batch",
    "ort-basic",
    "ort-disable",
    "ort-extended",
    "ort-inter2",
    "ort-no-arena",
    "improved-reference",
    "shared2",
    "split2",
    "shared4",
    "split4",
    "shared4threads2",
    "docker",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--phase15", action="store_true")
    args = parser.parse_args()
    test_file = "phase15-tests.xml" if args.phase15 else "tests.xml"
    names = (
        (*(f"phase15-{name}.json" for name in PHASE15_RESULTS), test_file)
        if args.phase15
        else RESULTS
    )
    measurements = {name: (args.results / name).read_bytes() for name in names}
    # Keep test names, timings and outcomes, but omit the CI/workstation hostname.
    suite = ET.fromstring(measurements[test_file])
    for element in suite.iter("testsuite"):
        element.attrib.pop("hostname", None)
    measurements[test_file] = ET.tostring(suite, encoding="utf-8", xml_declaration=True)
    checksums = {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in measurements.items()
    }
    filename = "phase15-measurements.zip" if args.phase15 else "measurements.zip"
    with ZipFile(args.results / filename, "w") as archive:
        for name, payload in measurements.items():
            archive.writestr(
                ZipInfo(name), payload, compress_type=ZIP_DEFLATED, compresslevel=9
            )
        archive.writestr(ZipInfo("SHA256.json"), json.dumps(checksums, indent=2) + "\n")


if __name__ == "__main__":
    main()
