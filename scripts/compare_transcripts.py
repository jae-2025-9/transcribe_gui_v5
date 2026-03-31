#!/usr/bin/env python3
import argparse
import difflib
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare transcript markdown files")
    parser.add_argument("--a", required=True, help="Path to transcript A")
    parser.add_argument("--b", required=True, help="Path to transcript B")
    parser.add_argument("--a-label", default="A", help="Label for transcript A")
    parser.add_argument("--b-label", default="B", help="Label for transcript B")
    parser.add_argument("--out-md", required=True, help="Path to write markdown report")
    parser.add_argument("--out-json", default=None, help="Optional path to write JSON metrics")
    return parser.parse_args()


def read_transcript(path: Path) -> str:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        lines.append(line)
    return "\n".join(lines).strip()


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def levenshtein(seq1, seq2) -> int:
    if len(seq1) < len(seq2):
        seq1, seq2 = seq2, seq1
    previous = list(range(len(seq2) + 1))
    for i, item1 in enumerate(seq1, start=1):
        current = [i]
        for j, item2 in enumerate(seq2, start=1):
            insertions = previous[j] + 1
            deletions = current[j - 1] + 1
            substitutions = previous[j - 1] + (0 if item1 == item2 else 1)
            current.append(min(insertions, deletions, substitutions))
        previous = current
    return previous[-1]


def text_stats(text: str) -> dict:
    chars = len(text)
    char_no_space = len(re.sub(r"\s+", "", text))
    tokens = [token for token in re.split(r"\s+", text) if token]
    lines = [line for line in text.splitlines() if line.strip()]
    return {
        "chars": chars,
        "chars_no_space": char_no_space,
        "tokens": len(tokens),
        "lines": len(lines),
    }


def similarity_metrics(a_text: str, b_text: str) -> dict:
    a_chars = list(a_text)
    b_chars = list(b_text)
    a_tokens = [token for token in re.split(r"\s+", a_text) if token]
    b_tokens = [token for token in re.split(r"\s+", b_text) if token]

    char_product = len(a_chars) * len(b_chars)
    token_product = len(a_tokens) * len(b_tokens)

    char_dist = None
    if char_product <= 20_000_000:
        char_dist = levenshtein(a_chars, b_chars)

    token_dist = None
    if token_product <= 50_000_000:
        token_dist = levenshtein(a_tokens, b_tokens)

    char_den = max(1, max(len(a_chars), len(b_chars)))
    token_den = max(1, max(len(a_tokens), len(b_tokens)))

    return {
        "char_edit_distance": char_dist,
        "char_similarity": (
            1.0 - (char_dist / char_den)
            if char_dist is not None
            else difflib.SequenceMatcher(None, a_text, b_text).ratio()
        ),
        "token_edit_distance": token_dist,
        "token_similarity": (
            1.0 - (token_dist / token_den)
            if token_dist is not None
            else difflib.SequenceMatcher(None, a_tokens, b_tokens).ratio()
        ),
        "char_metric": "levenshtein" if char_dist is not None else "sequence_matcher_ratio",
        "token_metric": "levenshtein" if token_dist is not None else "sequence_matcher_ratio",
    }


def write_markdown(
    out_path: Path,
    a_label: str,
    b_label: str,
    a_stats: dict,
    b_stats: dict,
    metrics: dict,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Transcript Comparison",
        "",
        f"- A: {a_label}",
        f"- B: {b_label}",
        "",
        "## Length Stats",
        "",
        f"- {a_label}: chars={a_stats['chars']}, chars_no_space={a_stats['chars_no_space']}, tokens={a_stats['tokens']}, lines={a_stats['lines']}",
        f"- {b_label}: chars={b_stats['chars']}, chars_no_space={b_stats['chars_no_space']}, tokens={b_stats['tokens']}, lines={b_stats['lines']}",
        "",
        "## Pairwise Similarity",
        "",
        f"- char_metric={metrics['char_metric']}",
        f"- char_edit_distance={metrics['char_edit_distance']}",
        f"- char_similarity={metrics['char_similarity']:.4f}",
        f"- token_metric={metrics['token_metric']}",
        f"- token_edit_distance={metrics['token_edit_distance']}",
        f"- token_similarity={metrics['token_similarity']:.4f}",
        "",
        "## Notes",
        "",
        "- This is a pairwise agreement report, not an absolute accuracy score.",
        "- Absolute WER/CER requires a human reference transcript.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    a_path = Path(args.a).expanduser().resolve()
    b_path = Path(args.b).expanduser().resolve()
    out_md = Path(args.out_md).expanduser().resolve()
    out_json = Path(args.out_json).expanduser().resolve() if args.out_json else None

    a_text = normalize_text(read_transcript(a_path))
    b_text = normalize_text(read_transcript(b_path))

    a_stats = text_stats(a_text)
    b_stats = text_stats(b_text)
    metrics = similarity_metrics(a_text, b_text)

    write_markdown(out_md, args.a_label, args.b_label, a_stats, b_stats, metrics)

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "a_label": args.a_label,
                    "b_label": args.b_label,
                    "a_path": str(a_path),
                    "b_path": str(b_path),
                    "a_stats": a_stats,
                    "b_stats": b_stats,
                    "metrics": metrics,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
