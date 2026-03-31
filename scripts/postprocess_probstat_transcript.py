#!/usr/bin/env python3
import argparse
import re
from pathlib import Path


DOMAIN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bx1\b", re.I), "X1"),
    (re.compile(r"\bx2\b", re.I), "X2"),
    (re.compile(r"\bxt\b", re.I), "X2"),
    (re.compile(r"\bxi\b", re.I), "Xi"),
    (re.compile(r"\bjoin[t]?\s+pdf\b", re.I), "joint PDF"),
    (re.compile(r"\bpdf\b", re.I), "PDF"),
    (re.compile(r"\bpmf\b", re.I), "PMF"),
    (re.compile(r"\bcdf\b", re.I), "CDF"),
    (re.compile(r"\bmle\b", re.I), "MLE"),
    (re.compile(r"\bmarginal\s+pdf\b", re.I), "marginal PDF"),
    (re.compile(r"\bcovariance\b", re.I), "covariance"),
    (re.compile(r"\bcorrelation\s+coefficient\b", re.I), "correlation coefficient"),
    (re.compile(r"\bcontinuous\b", re.I), "continuous"),
    (re.compile(r"\bdiscrete\b", re.I), "discrete"),
    (re.compile(r"\blike into function\b", re.I), "likelihood function"),
    (re.compile(r"\blike the function\b", re.I), "likelihood function"),
    (re.compile(r"\blife grid\b", re.I), "likelihood"),
    (re.compile(r"\bunknown parameter\b", re.I), "unknown parameter"),
    (re.compile(r"\bsample observation\b", re.I), "sample observation"),
    (re.compile(r"조인트\s*피디"), "조인트 PDF"),
    (re.compile(r"조인트\s*피기에"), "조인트 PDF"),
    (re.compile(r"조인트\s*피드"), "조인트 PDF"),
    (re.compile(r"조인트\s*피해"), "조인트 PDF"),
    (re.compile(r"마지날\s*피디"), "marginal PDF"),
    (re.compile(r"마지날\s*pdf", re.I), "marginal PDF"),
    (re.compile(r"랜덤\s*(배력|배럴|배경|배역|베리어블|배리어블)"), "랜덤 변수"),
    (re.compile(r"평등\s*분산"), "평균 분산"),
    (re.compile(r"공공산"), "공분산"),
    (re.compile(r"코베리언스"), "covariance"),
    (re.compile(r"상관계에서는"), "상관계수는"),
    (re.compile(r"표준편지"), "표준편차"),
    (re.compile(r"자유로그"), "자연로그"),
    (re.compile(r"로그인"), "로그는"),
    (re.compile(r"미군함"), "미분함"),
    (re.compile(r"미 분함"), "미분함"),
    (re.compile(r"도안수"), "도함수"),
    (re.compile(r"지스크립트"), "discrete"),
    (re.compile(r"디스크립트"), "discrete"),
    (re.compile(r"컨티뉴스"), "continuous"),
    (re.compile(r"파란\s*공"), "파랑공"),
    (re.compile(r"빨간\s*공"), "빨강공"),
    (re.compile(r"파란\s*부분"), "파랑공"),
    (re.compile(r"파란\s*공식"), "파랑공"),
    (re.compile(r"파란\s*공연"), "파랑공의"),
    (re.compile(r"파랑공인\s*개수"), "파랑공의 개수"),
]

FILLER_PATTERNS = [
    re.compile(r"^(으흠|음|오케이|okay|ok|네|자)$", re.I),
    re.compile(r"^(이봐|뱅고|뱀부|살 뽀뽀)$"),
]

PARTICLE_RE = re.compile(r"[A-Za-z0-9가-힣]+(은|는|이|가|을|를|에|의|도|만|과|와|로|으로|에서|에게|한테|부터|까지)$")
PREDICATE_RE = re.compile(r"[A-Za-z0-9가-힣]+(다|요|죠|네|까|니다|입니다|어요|아요|해요|했다|합니다|되는|된다|됐어요|있어요|없어요|있다|없다)$")
ASCII_TOKEN_RE = re.compile(r"[A-Za-z]{3,}")

DOMAIN_TOKENS = {
    "X1",
    "X2",
    "Xi",
    "PDF",
    "PMF",
    "CDF",
    "likelihood",
    "joint",
    "파랑공",
    "빨강공",
    "평균",
    "분산",
    "미분",
    "로그",
    "시그마",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process probability/statistics transcript markdown")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def read_markdown_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        if line:
            lines.append(line)
    return lines


def token_count(text: str) -> int:
    return len([token for token in re.split(r"\s+", text) if token])


def hangul_ratio(text: str) -> float:
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    return sum(1 for ch in chars if re.match(r"[가-힣]", ch)) / len(chars)


def normalize_line(text: str) -> str:
    line = text.strip()
    for pattern, repl in DOMAIN_PATTERNS:
        line = pattern.sub(repl, line)
    line = re.sub(r"\s+", " ", line)
    line = re.sub(r"\s+([,.!?])", r"\1", line)
    line = line.strip(" ,")
    return line


def has_domain_token(text: str) -> bool:
    lowered = text.lower()
    return any(token.lower() in lowered for token in DOMAIN_TOKENS)


def ascii_token_ratio(text: str) -> float:
    tokens = [token for token in re.split(r"\s+", text) if token]
    if not tokens:
        return 0.0
    return sum(1 for token in tokens if ASCII_TOKEN_RE.fullmatch(token)) / len(tokens)


def particle_count(text: str) -> int:
    return sum(1 for token in re.split(r"\s+", text) if PARTICLE_RE.fullmatch(token))


def predicate_count(text: str) -> int:
    return sum(1 for token in re.split(r"\s+", text) if PREDICATE_RE.fullmatch(token))


def is_sentence_like(text: str) -> bool:
    return bool(re.search(r"[.!?]$|[다요죠네까]$", text))


def line_quality(line: str) -> float:
    tokens = token_count(line)
    if tokens == 0:
        return 0.0
    hangul = hangul_ratio(line)
    particles = particle_count(line)
    predicates = predicate_count(line)
    domain = 1.0 if has_domain_token(line) else 0.0
    sentence = 1.0 if is_sentence_like(line) else 0.0
    short_penalty = 0.0 if tokens >= 4 else 0.25
    long_penalty = 0.12 if tokens > 26 else 0.0
    mixed_cjk_penalty = 0.2 if re.search(r"[一-龥ぁ-んァ-ン]{2,}", line) else 0.0
    score = (
        (hangul * 0.28)
        + (min(particles, 2) / 2.0 * 0.2)
        + (min(predicates, 2) / 2.0 * 0.16)
        + (domain * 0.22)
        + (sentence * 0.14)
    )
    return score - short_penalty - long_penalty - mixed_cjk_penalty


def should_drop(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if any(pattern.fullmatch(stripped) for pattern in FILLER_PATTERNS):
        return True
    if token_count(stripped) < 3 and not has_domain_token(stripped):
        return True
    if hangul_ratio(stripped) < 0.45 and not has_domain_token(stripped):
        return True
    if ascii_token_ratio(stripped) > 0.34 and not has_domain_token(stripped):
        return True
    if re.search(r"[一-龥ぁ-んァ-ン]{3,}", stripped) and hangul_ratio(stripped) < 0.6:
        return True
    if stripped.count("000") > 0:
        return True
    if line_quality(stripped) < 0.33:
        return True
    return False


def expand_cue_boundaries(line: str) -> str:
    expanded = line
    for cue in ("자 갑니다", "오케이", "그러면", "그런데", "따라서", "보세요", "근데"):
        expanded = expanded.replace(f" {cue} ", f". {cue} ")
    return expanded


def split_long_lines(lines: list[str]) -> list[str]:
    split_lines: list[str] = []
    for line in lines:
        expanded = expand_cue_boundaries(line)
        if token_count(expanded) <= 28:
            split_lines.append(expanded.strip())
            continue

        pieces = re.split(r"(?<=[.!?])\s+", expanded)
        emitted = False
        for piece in pieces:
            stripped = piece.strip(" ,")
            if not stripped:
                continue
            if token_count(stripped) > 32:
                clauses = re.split(r"\s+(?=(?:자 갑니다|오케이|그러면|그런데|따라서|보세요|근데))", stripped)
                for clause in clauses:
                    clause = clause.strip(" ,")
                    if clause:
                        split_lines.append(clause)
                        emitted = True
            else:
                split_lines.append(stripped)
                emitted = True
        if not emitted:
            split_lines.append(expanded.strip())
    return split_lines


def maybe_merge(lines: list[str]) -> list[str]:
    merged: list[str] = []
    pending = ""
    for line in lines:
        current = line if not pending else f"{pending} {line}"
        if is_sentence_like(current) or token_count(current) >= 18:
            merged.append(current.strip())
            pending = ""
        else:
            pending = current.strip()
    if pending:
        merged.append(pending)
    return merged


def main() -> int:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()

    cleaned = []
    for line in read_markdown_lines(in_path):
        normalized = normalize_line(line)
        if should_drop(normalized):
            continue
        cleaned.append(normalized)

    cleaned = split_long_lines(cleaned)
    cleaned = [normalize_line(line) for line in cleaned if not should_drop(line)]
    cleaned = maybe_merge(cleaned)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("# Transcript\n\n")
        for line in cleaned:
            handle.write(f"- {line}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
