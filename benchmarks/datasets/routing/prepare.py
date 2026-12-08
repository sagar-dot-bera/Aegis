"""Generate reproducible, rubric-labeled English complexity prompts."""

import argparse
from pathlib import Path

from benchmarks.runners.common import ordered_corpus, write_json

# Each pair supplies disjoint prompt templates; subject banks are also split.
FAMILIES = {
    "factual": (
        "weak",
        "What is the capital of {place}?",
        "Name the continent that {place} is part of.",
    ),
    "classification": (
        "weak",
        "Label this review positive or negative: 'The {topic} was wonderful.'",
        "Choose a topic (weather or sport) for: 'At {place}, the match finished 2–0.'",
    ),
    "extraction": (
        "weak",
        "Extract the count from: 'Warehouse delivered {n} units of {topic}.'",
        "Return just the city in: 'The next conference is in {place}.'",
    ),
    "summarization": (
        "moderate",
        "Summarize the unresolved decisions: {topic} passed review; budget is pending; vendor A cannot deliver in June; vendor B needs prepayment. Distinguish decisions from open questions.",
        "Write a two-sentence executive brief: The {topic} pilot helped two teams, failed for a third due to training, and was extended only at {place}. Keep the caveat.",
    ),
    "math": (
        "strong",
        "A sensor starts at {n} and changes by +3 or -2 each step with probabilities 0.4 and 0.6. Derive a recurrence for reaching either 0 or 80 by step 60 and justify how overshoots are handled.",
        "Derive an exact expectation and variance for the number of isolated seats when {n} distinct people are arranged uniformly on a cycle of 100 seats.",
    ),
    "code": (
        "strong",
        "Design and implement a bounded async batcher in Python with time and size flush, cancellation-safe shutdown, per-item errors, and deterministic tests. Capacity begins at {n}.",
        "Write a Rust iterator for merging {n} sorted event streams with stable tie ordering and bounded memory. Explain lifetime and error behavior.",
    ),
    "debugging": (
        "strong",
        "Diagnose a race in a cache with {n} workers: a refresh reads a snapshot, awaits network I/O, then writes unconditionally while invalidation clears entries. Provide a minimal correct redesign and two interleaving tests.",
        "A retrying queue acknowledges a job before committing its side effect. Sometimes {n} consecutive workers crash. Analyze both loss and duplication paths and propose transactional semantics with a recovery test.",
    ),
    "logic": (
        "strong",
        "Specify and prove the invariant for publishing {n} items from two queues if all same-key events must stay ordered while unrelated events may be reordered.",
        "Give a constructive schedule or prove none exists: 5 shifts, {n} total assignments, no one works twice consecutively, pair restrictions depend on prior assignments. State any needed missing constraints.",
    ),
    "instructions": (
        "moderate",
        "For {topic}, give exactly three proposed improvements. Format each as a title, an owner role, and a question; do not invent approval status.",
        "Draft a four-step checklist for importing records about {topic}; steps must alternate verification and action and the final step must mention rollback.",
    ),
    "ambiguous": (
        "moderate",
        "Improve the {topic} report. What questions would you ask before changing it?",
        "We need to fix {topic} in {place}. Suggest a useful first response without assuming the desired outcome.",
    ),
    "context": (
        "moderate",
        "Find the single changed status at the end; return old and new values. {context} The {topic} status changed from pending to approved.",
        "Read the record and list the two exception sites. {context} Only {place} and Bay Four opted out.",
    ),
}
COUNTRIES = (
    "Portugal",
    "Canada",
    "Ghana",
    "Finland",
    "Japan",
    "Peru",
    "Poland",
    "Kenya",
    "Vietnam",
    "Norway",
    "Ireland",
    "Chile",
    "France",
    "Germany",
    "Belgium",
    "Sweden",
    "Estonia",
    "Latvia",
    "Spain",
    "Italy",
    "Austria",
    "Greece",
    "Romania",
    "Croatia",
    "Ukraine",
    "Tunisia",
    "Morocco",
    "Egypt",
    "Senegal",
    "Nigeria",
    "Angola",
    "Rwanda",
    "Uganda",
    "Tanzania",
    "Ethiopia",
    "Namibia",
    "Botswana",
    "Zambia",
    "Bangladesh",
    "Nepal",
    "India",
    "Thailand",
    "Laos",
    "Cambodia",
    "Mongolia",
    "Argentina",
    "Uruguay",
)
CITIES = (
    "Lisbon",
    "Ottawa",
    "Accra",
    "Helsinki",
    "Tokyo",
    "Lima",
    "Warsaw",
    "Nairobi",
    "Hanoi",
    "Oslo",
    "Dublin",
    "Santiago",
    "Paris",
    "Berlin",
    "Brussels",
    "Stockholm",
    "Tallinn",
    "Riga",
    "Madrid",
    "Rome",
    "Vienna",
    "Athens",
    "Bucharest",
    "Zagreb",
    "Kyiv",
    "Tunis",
    "Rabat",
    "Cairo",
    "Dakar",
    "Abuja",
    "Luanda",
    "Kigali",
    "Kampala",
    "Dodoma",
    "Addis Ababa",
    "Windhoek",
    "Gaborone",
    "Lusaka",
    "Dhaka",
    "Kathmandu",
    "New Delhi",
    "Bangkok",
    "Vientiane",
    "Phnom Penh",
    "Ulaanbaatar",
    "Buenos Aires",
    "Montevideo",
)
TOPICS = (
    "solar audit",
    "garden shed",
    "transit map",
    "school meals",
    "lake study",
    "field guide",
    "textile sample",
    "workshop",
    "archive import",
    "trail repair",
    "recycling survey",
    "bridge inspection",
    "tool library",
    "public mural",
    "outdoor market",
    "bicycle registry",
    "seed bank",
    "library renovation",
    "community choir",
    "repair café",
    "bus timetable",
    "street lighting",
    "book exchange",
    "water monitor",
    "audio archive",
    "roof retrofit",
    "job fair",
    "language class",
    "bike path",
    "park sign",
    "wetland survey",
    "museum kiosk",
    "well inspection",
    "nature trail",
    "community kitchen",
    "library staffing",
    "river gauge",
    "train schedule",
    "orchard",
    "picnic shelter",
    "bird census",
    "bike workshop",
    "street archive",
    "soil study",
    "craft fair",
    "water fountain",
    "weather station",
)


def build():
    rows = []
    for family, (label, calibration_template, test_template) in FAMILIES.items():
        for index in range(47):
            calibration = index < 12
            template = calibration_template if calibration else test_template
            place = COUNTRIES[index] if family == "factual" else CITIES[index]
            topic = TOPICS[index]
            context = " Standard notes were reviewed and no change was recorded. " * (
                75 + index * 3 if index < 42 else 280
            )
            text = template.format(
                place=place, topic=topic, n=index + 4, context=context
            )
            rows.append(
                {
                    "id": f"{family}-{index:02d}",
                    "family": family,
                    "label": label,
                    "split": "calibration" if calibration else "test",
                    "text": text,
                }
            )
    return ordered_corpus(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = build()
    print(f"{len(rows)} examples; sha256={write_json(args.output, rows)}")


if __name__ == "__main__":
    main()
