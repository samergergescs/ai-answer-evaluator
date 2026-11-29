# AI Answer Evaluator

A small Python command-line tool that scores how well AI-generated answers
match a reference answer, and ranks them best-first. It turns the judgement
work done in AI-training projects (rating and comparing model answers) into
simple, readable code.

Pure Python standard library: no installs needed.

## What it does

Given a question, a reference answer, and several candidate answers, it scores
each candidate from 0 to 100 on:

| Sub-score | Meaning | Weight |
| --- | --- | --- |
| Keyword coverage | How many of the reference's important words appear | 50% |
| Similarity | Word overlap plus character-sequence match | 35% |
| Length fit | How close the answer's length is to the reference | 15% |

The weighted total maps to a human-style grade
(excellent / good / weak / poor), candidates are ranked, and a full report is
saved as CSV.

## Run it

```bash
python evaluator.py examples/sample_data.json
```

Input format (`examples/sample_data.json`):

```json
{
  "question": "...",
  "reference_answer": "...",
  "candidates": [
    {"model": "model-a", "answer": "..."},
    {"model": "model-b", "answer": "..."}
  ]
}
```

## Project structure

```
ai-answer-evaluator/
├── evaluator.py               # the whole tool, commented step by step
└── examples/sample_data.json  # an example task with three answers
```

## What I learned from it

- Turning a human review rubric into deterministic scoring functions.
- Text processing with the standard library: tokenizing, stop-word removal,
  `difflib` sequence matching.
- CLI design: JSON in, ranked console report plus CSV out.
- Why no single metric is enough: an answer can repeat keywords and still be
  off-topic, so the tool blends three signals.

See `README_AR.md` for a plain Arabic walkthrough of the code.

## Ideas to extend it

- Accept whole CSV batches of questions, not one JSON task.
- Add a rubric file so each dimension (factuality, tone, safety) is scored
  separately, like real AI-training guidelines.
- Plug in an embeddings model for semantic similarity instead of word overlap.
