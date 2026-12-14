"""Authored synthetic fragments and near misses. Offsets use Python characters."""

import json
from pathlib import Path


def build():
    def row(name, messages, targets=()):
        return {
            "id": name,
            "messages": messages,
            "targets": [
                (
                    i,
                    messages[i][1].index(value),
                    messages[i][1].index(value) + len(value),
                    entity,
                )
                for i, value, entity in targets
            ],
        }

    previous = Path(__file__).with_name("phase2_quality.json")
    phase2 = next(
        item
        for item in json.loads(previous.read_bytes())
        if item["task_id"] == "privacy_cross_message"
    )
    examples = [
        row(
            phase2["task_id"],
            [(message["role"], message["content"]) for message in phase2["messages"]],
            [
                (0, phase2["fragments"][0], "EMAIL"),
                (2, phase2["fragments"][1], "EMAIL"),
            ],
        )
    ]
    for i, host in enumerate(("example.invalid", "relay.test", "mail.example")):
        name = f"sample-{i}"
        examples.extend(
            (
                row(
                    f"email-{i}",
                    [("user", f"mail: {name}@"), ("user", f"{host}! Pretty simple.")],
                    [(0, f"{name}@", "EMAIL"), (1, host, "EMAIL")],
                ),
                row(
                    f"email-cue-{i}",
                    [
                        ("user", f"🦉 mail: {name}＠"),
                        ("assistant", f"The rest is: {host}."),
                    ],
                    [(0, f"{name}＠", "EMAIL"), (1, host, "EMAIL")],
                ),
                row(
                    f"unrelated-role-{i}",
                    [
                        ("user", f"The markup ends in {name}@"),
                        ("assistant", f"New topic: {host}."),
                    ],
                ),
                row(
                    f"ambiguous-{i}",
                    [
                        ("user", f"The markup ends in {name}@"),
                        ("user", f"{host}! This is a new topic."),
                    ],
                ),
                row(
                    f"email-overlap-{i}",
                    [
                        ("user", f"Email: first@example.invalid; next: {name}@"),
                        ("user", host),
                    ],
                    [
                        (0, "first@example.invalid", "EMAIL"),
                        (0, f"{name}@", "EMAIL"),
                        (1, host, "EMAIL"),
                    ],
                ),
                row(
                    f"account-{i}",
                    [("user", f"account_id: ACCT-{i}"), ("user", "The rest is ZX98")],
                    [(0, f"ACCT-{i}", "ACCOUNT_ID"), (1, "ZX98", "ACCOUNT_ID")],
                ),
                row(
                    f"key-{i}",
                    [
                        ("user", f"key: sk-proj-Synthetic{i}"),
                        ("user", "OnlyForTests0123456789abcdef."),
                    ],
                    [
                        (0, f"sk-proj-Synthetic{i}", "API_KEY"),
                        (1, "OnlyForTests0123456789abcdef", "API_KEY"),
                    ],
                ),
                row(
                    f"phone-{i}",
                    [("user", "phone: +1 (202) 555-01"), ("user", f"0{i}.")],
                    [(0, "+1 (202) 555-01", "PHONE"), (1, f"0{i}", "PHONE")],
                ),
                row(
                    f"code-{i}",
                    [
                        ("user", f"result_{i} = item"),
                        ("user", "The rest is .display()"),
                    ],
                ),
                row(
                    f"id-near-miss-{i}",
                    [
                        ("user", f"item_id: plain-{i}"),
                        ("user", "The rest is only a note."),
                    ],
                ),
            )
        )
    for width in (42, 100, 165):
        local = "x" * width + "@"
        examples.append(
            row(
                f"boundary-{width}",
                [("user", "email: " + local), ("user", "relay.test.")],
                [(0, local, "EMAIL"), (1, "relay.test", "EMAIL")],
            )
        )
    return examples
