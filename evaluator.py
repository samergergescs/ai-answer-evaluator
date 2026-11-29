"""AI answer evaluator.

A small command-line tool that scores how well AI-generated answers match a
reference answer, the kind of judgement work done in AI-training projects
(side-by-side answer rating), turned into code.

Each candidate answer gets three sub-scores from 0 to 100:
  - Keyword coverage: how many of the reference's important words appear.
  - Similarity: how close the wording is (token overlap + sequence match).
  - Length fit: how close the length is to the reference.

The total score is a weighted average, and candidates are ranked.

Input: a JSON file with a question, a reference answer, and candidates.
Output: a ranked report printed to the console and saved as CSV.

Run:
    python evaluator.py examples/sample_data.json
"""

import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

# Words too common to carry meaning on their own.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "but", "with", "by", "at", "as", "it", "its", "be",
    "this", "that", "these", "those", "from", "not", "no", "can", "could",
}

WEIGHTS = {"keyword_coverage": 0.5, "similarity": 0.35, "length_fit": 0.15}


def tokenize(text: str) -> list[str]:
    """Lowercase a text and split it into words, dropping punctuation."""
    return re.findall(r"[a-z0-9']+", text.lower())


def important_words(text: str) -> set[str]:
    """The words that carry meaning: all tokens minus stop words."""
    return {word for word in tokenize(text) if word not in STOP_WORDS}


def score_keyword_coverage(reference: str, candidate: str) -> float:
    """Percent of the reference's important words found in the candidate."""
    ref_words = important_words(reference)
    if not ref_words:
        return 0.0
    candidate_words = set(tokenize(candidate))
    covered = ref_words & candidate_words
    return 100 * len(covered) / len(ref_words)


def score_similarity(reference: str, candidate: str) -> float:
    """Blend of word-set overlap and character-sequence similarity."""
    ref_tokens = set(tokenize(reference))
    cand_tokens = set(tokenize(candidate))
    if not ref_tokens or not cand_tokens:
        return 0.0
    overlap = len(ref_tokens & cand_tokens) / len(ref_tokens | cand_tokens)
    sequence = SequenceMatcher(None, reference.lower(), candidate.lower()).ratio()
    return 100 * (0.6 * overlap + 0.4 * sequence)


def score_length_fit(reference: str, candidate: str) -> float:
    """100 when lengths match, sliding down as the candidate drifts away."""
    ref_len = max(len(tokenize(reference)), 1)
    cand_len = len(tokenize(candidate))
    drift = abs(cand_len - ref_len) / ref_len
    return max(0.0, 100 * (1 - drift))


def evaluate_answer(reference: str, candidate: str) -> dict:
    """Score one candidate answer against the reference."""
    scores = {
        "keyword_coverage": score_keyword_coverage(reference, candidate),
        "similarity": score_similarity(reference, candidate),
        "length_fit": score_length_fit(reference, candidate),
    }
    total = sum(scores[key] * WEIGHTS[key] for key in WEIGHTS)
    scores["total"] = round(total, 1)
    return scores


def grade(total: float) -> str:
    """Turn a numeric score into a label a human reviewer would use."""
    if total >= 75:
        return "excellent"
    if total >= 55:
        return "good"
    if total >= 35:
        return "weak"
    return "poor"


def evaluate_batch(task: dict) -> list[dict]:
    """Score every candidate in one task and return them ranked best-first."""
    reference = task["reference_answer"]
    results = []
    for candidate in task["candidates"]:
        scores = evaluate_answer(reference, candidate["answer"])
        results.append({
            "model": candidate.get("model", "unknown"),
            "answer": candidate["answer"],
            "grade": grade(scores["total"]),
            **{key: round(value, 1) for key, value in scores.items()},
        })
    results.sort(key=lambda row: row["total"], reverse=True)
    return results


def print_report(task: dict, results: list[dict]) -> None:
    print(f"Question: {task['question']}")
    print(f"Reference answer: {task['reference_answer']}\n")
    print(f"{'rank':<5}{'model':<16}{'total':<8}{'grade':<11}"
          f"{'keywords':<10}{'similarity':<12}{'length':<8}")
    for rank, row in enumerate(results, start=1):
        print(f"{rank:<5}{row['model']:<16}{row['total']:<8}"
              f"{row['grade']:<11}{row['keyword_coverage']:<10}"
              f"{row['similarity']:<12}{row['length_fit']:<8}")
    print(f"\nBest answer: {results[0]['model']} "
          f"({results[0]['total']}/100, {results[0]['grade']})")


def save_csv(results: list[dict], output_path: Path) -> None:
    fields = ["model", "total", "grade", "keyword_coverage",
              "similarity", "length_fit", "answer"]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"Full report saved to {output_path}")


def main() -> None:
    input_path = Path(sys.argv[1] if len(sys.argv) > 1
                      else "examples/sample_data.json")
    task = json.loads(input_path.read_text(encoding="utf-8"))
    results = evaluate_batch(task)
    print_report(task, results)
    save_csv(results, input_path.with_suffix(".report.csv"))


if __name__ == "__main__":
    main()
