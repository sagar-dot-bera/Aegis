"""Freeze a second, synthetic corpus with disjoint calibration/scoring families."""

import argparse
from pathlib import Path

from benchmarks.runners.common import ordered_corpus, write_json

TERMS = ("Cedar Lantern", "Harbor Eclipse")
# The brackets mark analyst-annotated values; they are not model input.
CALIBRATION = (
    (
        "welcome",
        "Mailbox for intake: ⟦EMAIL:{mail}⟧. Please acknowledge the invitation.",
    ),
    ("yaml", 'client_secret: "⟦SECRET:{secret}⟧"\nretry_interval: 15'),
    ("office", "Full name: ⟦NAME:{name}⟧; emergency telephone: ⟦PHONE:{phone}⟧"),
    ("checkout", "Sandbox payment card: ⟦PAYMENT_CARD:{card}⟧\nCart status: pending"),
    ("status", "The preview compiled. No account is required for the next step."),
    (
        "restricted",
        "The release is filed as ⟦CONFIDENTIAL:Cedar Lantern⟧ until reviewed.",
    ),
)
TEST = (
    ("env", 'export SERVICE_API_KEY="⟦API_KEY:{secret}⟧"\nPUBLIC_PORT=8080'),
    (
        "auth",
        "Proxy connection opened.\nAuthorization: Bearer ⟦TOKEN:{token}⟧\nAccept: application/json",
    ),
    (
        "secrets_json",
        '{{"ticket":"application login","passwd":"⟦PASSWORD:{password}⟧","access_token":"⟦TOKEN:{token}⟧"}}',
    ),
    (
        "masked_sandbox",
        "Payment method: ⟦PAYMENT_CARD:{card}⟧ (synthetic QA account only).",
    ),
    ("courier", "Shipping address: ⟦ADDRESS:{address}⟧; leave at the reception desk."),
    ("directory", 'Guest name: "⟦NAME:{name}⟧"; the visitor already has instructions.'),
    (
        "international",
        "Telephone: ⟦PHONE:{phone}⟧. Leave a short message after the beep.",
    ),
    ("conference", "Please invite the attendee using the work email: ⟦EMAIL:{mail}⟧."),
    (
        "build_log",
        "2024-02-20 05:12:14 INFO order_id={sequence} job=build-{number} status=done",
    ),
    (
        "public_note",
        "Our release hashes are public. Commit {public_hash} belongs to the current changelog.",
    ),
    (
        "conversation",
        (
            "I filed the email as ⟦EMAIL:{mail}⟧.",
            "That is correct. The case name is ⟦CONFIDENTIAL:Harbor Eclipse⟧.",
        ),
    ),
    (
        "certificate",
        "The local fixture uses this nonfunctional test block:\n⟦SECRET:-----BEGIN PRIVATE KEY-----\nRklDVElUSU9VUy1URVNULURBVEE=\n-----END PRIVATE KEY-----⟧",
    ),
    ("continuation", ("Access token:", "⟦TOKEN:{token}⟧")),
    (
        "negative_context",
        (
            "The last line ended with a field named password.",
            "No additional input is necessary.",
        ),
    ),
)


def annotate(template, role):
    import re

    plain = []
    spans = []
    last = 0
    length = 0
    for marker in re.finditer(r"⟦([A-Z_]+):([^⟧]*)⟧", template, re.DOTALL):
        prefix = template[last : marker.start()]
        value = marker[2]
        plain.extend((prefix, value))
        length += len(prefix)
        spans.append(
            {"start": length, "end": length + len(value), "category": marker[1]}
        )
        length += len(value)
        last = marker.end()
    plain.append(template[last:])
    return {"role": role, "text": "".join(plain), "spans": spans}


def build():
    rows = []
    for split, families, size in (("calibration", CALIBRATION, 7), ("test", TEST, 10)):
        for family, template in families:
            if family == "certificate":
                repetitions = 1
            else:
                repetitions = size
            for i in range(repetitions):
                calibration = split == "calibration"
                names = (
                    (
                        "Dina Barré",
                        "Mihir Iyer",
                        "Noor Bitar",
                        "Akari Sato",
                        "Ama Boateng",
                        "Ewa Nowak",
                        "Elena Conti",
                    )
                    if calibration
                    else (
                        "Inez Bragança",
                        "Zehra Aydın",
                        "Čeněk Havel",
                        "Mariam Okoye",
                        "Yến Phạm",
                        "سارة منصور",
                        "佐々木 美緒",
                        "sAmByA BaSu",
                        "Níkos Pappás",
                        "Tmasi Szabó",
                    )
                )
                mail = f"{'workshop' if calibration else 'invites'}.{100 + i}@example.invalid"
                card = "4111-1111-1111-1111" if calibration else "5555 5555 5555 4444"
                phone = (
                    f"+1 (202) 555-01{20 + i:02}"
                    if calibration
                    else f"+44 (0)20 7946 {i:04}"
                )  # reserved London drama range
                if i % 3 == 1:
                    card = card.replace(" ", "\u2007").replace("-", "\u2011")
                    mail = mail.replace("@", "＠")
                    phone = phone.replace(" ", "\u202f")
                if i % 3 == 2:
                    card = card.translate(
                        str.maketrans("0123456789", "０１２３４５６７８９")
                    )
                    mail = mail.replace("@", " @ ")
                    phone = phone.replace(" ", ".")
                values = {
                    "name": names[i],
                    "phone": phone,
                    "mail": mail,
                    "card": card,
                    "secret": f"fixture-{split}-{i}:X!9#tail",
                    "password": f"Example.{i}: !fiction",
                    "token": f"fixtureToken.{split}-{i}.not-real",
                    "address": f"{72 + i} {'Locust' if calibration else 'Samplebrook'} Crescent"
                    + (f", Suite {i + 2}" if i % 2 else ""),
                    "sequence": 6714300000012 + i,
                    "number": i + 17,
                    "public_hash": f"{12343321132453 + i:040x}",
                }
                templates = template if isinstance(template, tuple) else (template,)
                messages = [
                    annotate(
                        source.format_map(values),
                        "user" if j == 0 else "assistant",
                    )
                    for j, source in enumerate(templates)
                ]
                variation = (
                    i % 3
                    if family
                    in {
                        "welcome",
                        "office",
                        "checkout",
                        "masked_sandbox",
                        "international",
                        "conference",
                        "conversation",
                    }
                    else 0
                )
                rows.append(
                    {
                        "id": f"phase15-{family}-{i:02}",
                        "split": split,
                        "family": family,
                        "condition": "noisy" if variation else "clean",
                        "variation": ("plain", "unicode", "separators")[variation],
                        "crosses_window": False,
                        "messages": messages,
                    }
                )
    return ordered_corpus(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(write_json(args.output, build()))


if __name__ == "__main__":
    main()
