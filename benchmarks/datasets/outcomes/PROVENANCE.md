# Phase 2 pilot provenance and grading

The frozen routing pilot contains 40 tasks: five each in classification, extraction,
summarization, question answering, mathematical reasoning, coding/debugging, instruction
following and multi-turn dialogue. Each category has two calibration, one validation
and two held-out tasks (16/8/16 overall). No repeated problem instances or paraphrases
were put in different splits. Reduced samples use seed 20261208 and category/split strata.

Three mathematical prompts are human-authored [GSM8K test examples][gsm], indices 25,
102 and 901 (zero-based), with only an answer-format instruction appended.
The published final numeric answers are unchanged. The remaining 37 routing tasks
and ten privacy tasks are original synthetic fixtures. No private source material
or real PII is included. Public GSM8K questions can appear in training data, so
this is not a contamination-free model capability benchmark.

- Short answers use exact matching after trimming and case folding.
- Extraction and structured instruction tasks require closed JSON objects, correct
  value types and exact values. Each field contributes to precision, recall and F1.
- Math uses numeric equivalence with relative and absolute tolerance 1e-9, including fractions.
- Coding uses objective code-tracing or debugging questions. Generated code was not
  executed. Code-generation capability was not evaluated without an isolated executor.
- Summary scoring measures reference concept coverage and a one-sentence format check.
  Human review of retained outputs is needed to verify factuality, omissions,
  contradictions and irrelevant claims.
- The [privacy dataset](../privacy/phase2_quality.json) uses fictional people,
  addresses and credentials, reserved example domains and a reserved 202-555-01xx
  number, a standard test payment number, and a configured fabricated phrase.
  Its ten cases include repeated output references, JSON, multi-turn history,
  streaming and a split email. Short value matching is case-sensitive. Split
  entity fragments are annotated per message; they are not one contiguous span.

Each dataset has an adjacent canonical SHA-256 manifest (JSON with keys sorted,
ASCII escapes and Python's standard JSON separators). It pins prompts, labels,
order and splits independently of line endings. No live model outcomes had been
collected when the dataset was frozen. Do not update hashes to change grading
after measuring outcomes.

[gsm]: https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl

## Upstream GSM8K license

MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
