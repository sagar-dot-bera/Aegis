"""Fresh synthetic challenge cohort; labels are authored before inference."""

from benchmarks.runners.common import ordered_corpus

# Each entry is a different task template; numeric/site variants within that
# template are correlated, not independent samples.
SITES = (
    "Amber",
    "Birch",
    "Cedar",
    "Dune",
    "Elm",
    "Flint",
    "Grove",
    "Harbor",
    "Iris",
    "Jade",
)
TEMPLATES = {
    "facts": (
        "weak",
        "en",
        (
            "How many millimeters are in one meter?",
            "What geometric shape has exactly three sides?",
            "Name the punctuation symbol at the end of '{site}?'",
        ),
    ),
    "structured": (
        "weak",
        "en",
        (
            'Read only the status field from {{"site":"{site}","status":"queued","n":{n}}}.',
            "Classify '[{site}] Gate opened at noon' as an event or a forecast.",
            "Which of these values is a boolean: '{site}', {n}, or false?",
        ),
    ),
    "code_explanation": (
        "moderate",
        "en",
        (
            "Explain why Python's dict.fromkeys(range({n}), []) makes later list mutations visible under several keys. Show the corrected expression.",
            "Explain why f = [lambda: i for i in range({n})] gives repeated results. Contrast capture with evaluation.",
            "Explain what break does in a nested loop over {n} rows. Show how to exit both loops without exceptions.",
        ),
    ),
    "editing": (
        "moderate",
        "en",
        (
            "Write a two-sentence correction to a {site} event notice: {n} tickets are valid tomorrow, but not today. Put the action before the cause, without assigning blame.",
            "Rewrite the {site} equipment policy as a decision list: loans need approval; overdue loans stop new loans; faculty can appeal, not skip approval.",
            "Translate the {site} instruction into plain English for a new employee, keeping the two exceptions: log all returns unless the item is sealed or still on trial.",
        ),
    ),
    "short_reasoning": (
        "strong",
        "en",
        (
            "Prove the greedy-choice property for interval scheduling, not interval partitioning. Give a minimal counterexample for weighted intervals; scale example lengths by {n}.",
            "Solve the missionaries and cannibals puzzle with {n} people per group and a two-seat boat, or prove no solution. Specify the state graph and an invariant.",
            "For a {n}-vertex DAG, derive a method to count topological orders exactly and justify its worst-case complexity.",
        ),
    ),
    "debugging": (
        "strong",
        "en",
        (
            "A file writer renames a temp file before syncing data or the parent directory. Enumerate crash states and design portable recovery for a batch of {n} files.",
            "A service reads {n} counters from two replicas and tries to produce a linearizable snapshot. Give an interleaving that refutes local timestamps alone and design a repair.",
            "Implement a bounded k-way external sort for {n} files with stable ties, malformed records and interrupted merges. Specify invariants and executable tests.",
        ),
    ),
    "hindi": (
        "weak",
        "hi",
        (
            "'{site} में {n} कुर्सियाँ हैं।' इस वाक्य से केवल संख्या लिखिए।",
            "बताइए: बर्फ ठंडी होती है या गरम?",
            "'आज बारिश होगी।' क्या यह पूर्वानुमान है या प्रश्न?",
        ),
    ),
    "gujarati": (
        "moderate",
        "gu",
        (
            "{site} ખાતે શનિવારની સભા મુલતવી રહી છે. કારણ અને નવી તારીખ અંગેની અનિશ્ચિતતા દર્શાવતી બે વાક્યની સૂચના લખો.",
            "વિદ્યાર્થીને સમજાવો કે {n} ને શૂન્ય વડે ભાગી શકાતું નથી; ગુણાકારની મદદથી કારણ આપો.",
            "નીતિને બે મુદ્દામાં લખો: પ્રવેશ માટે પરવાનગી જોઈએ, પરંતુ આપત્તિમાં બહાર નીકળવા પરવાનગીની જરૂર નથી.",
        ),
    ),
    "mixed": (
        "strong",
        "mixed",
        (
            "આ cache design તપાસો: replicas reorder writes. Derive conditions for monotonic reads across {n} sessions and give a counterexample.",
            "पुराने ledger में {n} replicas हैं. Prove when a read quorum must intersect the preceding write quorum and explain why intersection alone is insufficient.",
            "Python queue में cancellation के दौरान {n} producers रह सकते हैं. Design an exactly-once local accounting invariant and demonstrate two tricky interleavings.",
        ),
    ),
    "conversation": (
        "strong",
        "en",
        (
            "Fix the race in the previous code. Give a correctness argument and a deterministic test.",
            "Continue the previous answer by deriving the invariant and showing a counterexample when it is violated.",
            "Compare the two documents above, resolve the conflict for interrupted commits and justify the recovery invariant.",
        ),
    ),
}


def build():
    rows = []
    for family, (label, language, templates) in TEMPLATES.items():
        for template_index, template in enumerate(templates):
            for index, site in enumerate(SITES):
                text = template.format(site=site, n=index + 4)
                messages = [("user", text)]
                if family == "conversation":
                    messages = [
                        ("system", "Do not assume crash recovery or FIFO ordering."),
                        ("user", f"At {site}, lease ownership persists after restart."),
                        (
                            "assistant",
                            "Code: read lease; await persist(); set lease. "
                            * (30 + index * 20),
                        ),
                        ("user", text),
                    ]
                if family in {"facts", "structured", "short_reasoning"} and index >= 7:
                    # Position the decisive instruction before, inside, or after
                    # a long record. Repetition is a controlled length stressor.
                    filler = f"Batch {site} log: no new marks. " * (
                        180 + (index - 7) * 290
                    )
                    text = (
                        text + "\n" + filler,
                        filler + "\n" + text + "\n" + filler,
                        filler + "\n" + text,
                    )[template_index]
                    messages = [("user", text)]
                rows.append(
                    {
                        "id": f"{family}-{template_index}-{index}",
                        "family": family,
                        "label": label,
                        "language": language,
                        "split": "fresh",
                        "messages": messages,
                    }
                )
    # Some short templates have no variation slot. Keep one copy rather than
    # overweight an identical prompt; retain separate long control cases.
    unique = {tuple(row["messages"]): row for row in rows}
    return ordered_corpus(unique.values())
