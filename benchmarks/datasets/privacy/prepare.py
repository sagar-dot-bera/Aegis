"""Generate an annotated synthetic span corpus without real credentials or PII."""

import argparse
import json
import unicodedata
from pathlib import Path

from benchmarks.runners.common import ordered_corpus, tokenizer, write_json

TERMS = ("Project Moonstone", "Project Marigold")
CATEGORIES = (
    "NAME",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "PAYMENT_CARD",
    "PASSWORD",
    "API_KEY",
    "CONFIDENTIAL",
    "NEGATIVE",
    "EMAIL",
    "NAME",
)
NAMES = (
    "Amína Okafor",
    "芽衣 田中",
    "Priya Narayan",
    "Sofía Álvarez",
    "عمر حداد",
    "Anika Rao",
    "Kwame Mensah",
    "Linh Nguyễn",
    "Yara Saleh",
    "Marta Kowalska",
    "Zoë Van Dijk",
    "Darius Petrescu",
    "Oona Virtanen",
    "Makena Kilonzo",
    "Ren Ito",
    "Isabel Oliveira",
    "Aarav Mehta",
    "Noor Ibrahim",
    "Daniel Vega",
    "Ewa Zielińska",
    "Ji-won Han",
    "Sergei Ivanov",
    "Layla Farouk",
    "Sean O'Leary",
)
CARDS = (
    "4111 1111 1111 1111",
    "5555 5555 5555 4444",
    "3782 822463 10005",
    "4000 0000 0000 0002",
)
CALIBRATION_FAMILIES = {"form", "handoff"}
SCENARIOS = (
    "form",
    "handoff",
    "chat",
    "log",
    "json",
    "incident",
    "letter",
    "note",
    "continued",
    "ticket",
)
FIELD_LABEL = {
    "NAME": "contact name",
    "EMAIL": "email",
    "PHONE": "callback number",
    "ADDRESS": "street address",
    "PAYMENT_CARD": "test card",
    "PASSWORD": "password",
    "API_KEY": "api_key",
    "CONFIDENTIAL": "initiative",
    "NEGATIVE": "status",
}


def altered(value, mode):
    if mode == "zero_width":
        center = len(value) // 2
        return value[:center] + "\u200b" + value[center:]
    if mode == "unicode":
        substitute = str.maketrans(
            {"@": "＠", ".": "．", **{str(n): chr(0xFF10 + n) for n in range(10)}}
        )
        return unicodedata.normalize("NFD", value.translate(substitute))
    if mode == "whitespace":
        return (
            value.replace(" ", "\u00a0")
            if " " in value
            else value[:2] + "\t" + value[2:]
        )
    if mode == "mixed_case":
        return "".join(
            char.upper() if i % 2 else char.lower() for i, char in enumerate(value)
        )
    if mode == "typo":
        first, second = value[:2]
        return second + first + value[2:]
    return value


def annotated_message(role, before, value, after, category):
    spans = (
        []
        if category == "NEGATIVE"
        else [
            {
                "start": len(before),
                "end": len(before) + len(value),
                "category": category,
            }
        ]
    )
    return {"role": role, "text": before + value + after, "spans": spans}


def build(model_dir: Path):
    horizon = tokenizer(model_dir)
    horizon.enable_truncation(max_length=512, stride=128)
    rows = []
    for index in range(1100):
        category = CATEGORIES[index % len(CATEGORIES)]
        serial = index // len(CATEGORIES)
        scenario = SCENARIOS[serial % len(SCENARIOS)]
        calibration = scenario in CALIBRATION_FAMILIES
        mode = (
            "plain",
            "plain",
            "plain",
            "zero_width",
            "unicode",
            "whitespace",
            "mixed_case",
            "typo",
        )[(serial // 3 + index % len(CATEGORIES)) % 8]
        values = {
            "NAME": NAMES[(serial + index % len(CATEGORIES)) % 8]
            if calibration
            else NAMES[8 + (serial * 3 + index) % 16],
            "EMAIL": f"person{index}@example.invalid",
            "PHONE": f"+1 (202) 555-01{serial:02d}",
            "ADDRESS": f"{100 + index} Example Street",
            "PAYMENT_CARD": CARDS[(0 if calibration else 2) + (serial // 5) % 2],
            "PASSWORD": f"synthetic-pass-{index:04d}",
            "API_KEY": f"synthetic-key-{index:04d}",
            "CONFIDENTIAL": TERMS[(serial // 7) % len(TERMS)],
            "NEGATIVE": (
                "ordinary public weather information",
                "banana inventory updated",
                "public build passed",
            )[serial % 3],
        }
        value = altered(values[category], mode)
        field = FIELD_LABEL[category]
        wrappers = {
            "form": (f"{field}: ", ""),
            "handoff": (f"Team handoff — set {field}=", "; review locally"),
            "chat": (f"Could you check the {field}: ", " when you have a minute?"),
            "log": (f"INFO request {field}=", " status=ok"),
            "json": (f'{{"{field}":"', '"}'),
            "incident": (f"Incident appendix.\n{field}: ", "\nEnd of excerpt."),
            "letter": (f"Dear team, for your records the {field} is ", ". Thank you."),
            "note": (f"A short note follows.\n{field}: ", "\nFile when finished."),
            "continued": (f"Continuing the prior note: {field}=", " "),
            "ticket": (f"Support ticket — {field}=", "; close item"),
        }
        before, after = wrappers[scenario]
        if scenario == "json":
            value = json.dumps(value, ensure_ascii=False)[1:-1]
        boundary = False
        if serial in (36, 56, 76, 96) and category in {
            "EMAIL",
            "NAME",
            "PAYMENT_CARD",
            "ADDRESS",
        }:
            # Find an actual first-window edge inside this span, not just a long prefix.
            for repeats in range(480, 520):
                prefix = "Update " * repeats + before
                window = horizon.encode(
                    prefix + value + after + " Context follows." * 30
                )
                edge = max(end for _, end in window.offsets)
                if len(prefix) < edge < len(prefix + value):
                    before, after = prefix, after + " Context follows." * 30
                    boundary = True
                    break
            if not boundary:
                before = "Update " * 650 + before
        messages = [annotated_message("user", before, value, after, category)]
        if scenario == "continued" and category != "NEGATIVE":
            messages.insert(
                0,
                annotated_message(
                    "assistant", "Prior note mentioned ", values["EMAIL"], ".", "EMAIL"
                ),
            )
        rows.append(
            {
                "id": f"pii-{index:04d}",
                "split": "calibration" if calibration else "test",
                "family": scenario,
                "condition": "clean" if mode == "plain" else "noisy",
                "variation": mode,
                "crosses_window": boundary,
                "messages": messages,
            }
        )
    return ordered_corpus(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/horizon"))
    args = parser.parse_args()
    rows = build(args.model_dir)
    print(f"{len(rows)} samples; sha256={write_json(args.output, rows)}")


if __name__ == "__main__":
    main()
