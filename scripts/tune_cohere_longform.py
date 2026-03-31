#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from compare_transcripts import normalize_text, read_transcript
from cohere_transcribe import quality_metrics


@dataclass(frozen=True)
class TuneConfig:
    chunk_seconds: float
    overlap_seconds: float
    max_new_tokens: int
    punctuation: int
    batch_size: int = 1

    @property
    def retry_chunk_seconds(self) -> float:
        return max(6.0, self.chunk_seconds - 3.0)

    @property
    def retry_overlap_seconds(self) -> float:
        return max(1.0, min(self.overlap_seconds, self.overlap_seconds - 0.5))

    @property
    def retry_max_new_tokens(self) -> int:
        return min(self.max_new_tokens, 80)

    @property
    def slug(self) -> str:
        return (
            f"c{self.chunk_seconds:g}_o{self.overlap_seconds:g}_"
            f"t{self.max_new_tokens}_p{self.punctuation}_b{self.batch_size}"
        ).replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune Cohere long-form chunking for Korean lecture context quality")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--clip-dir", required=True)
    parser.add_argument("--audio", required=True, help="Full audio path")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-proxy", type=float, default=90.0)
    parser.add_argument("--language", default="ko")
    parser.add_argument("--ffmpeg-filter", default="highpass=f=120,lowpass=f=7000,loudnorm=I=-16:LRA=11:TP=-1.5")
    return parser.parse_args()


def sorted_clips(clip_dir: Path) -> list[Path]:
    return sorted(clip_dir.glob("clip_*.wav"))


def build_coarse_configs() -> list[TuneConfig]:
    configs: list[TuneConfig] = []
    for chunk in (5.0, 6.0, 7.0, 8.0):
        for overlap in (2.5, 3.0, 3.5, 4.0):
            for max_tokens in (48, 64, 80):
                configs.append(
                    TuneConfig(
                        chunk_seconds=chunk,
                        overlap_seconds=overlap,
                        max_new_tokens=max_tokens,
                        punctuation=1,
                    )
                )
    return configs


def build_refined_configs(seeds: Iterable[TuneConfig]) -> list[TuneConfig]:
    configs: set[TuneConfig] = set()
    for seed in seeds:
        for chunk in (
            max(6.0, seed.chunk_seconds - 1.0),
            seed.chunk_seconds,
            seed.chunk_seconds + 1.0,
        ):
            for overlap in (
                max(1.0, seed.overlap_seconds - 0.5),
                seed.overlap_seconds,
                seed.overlap_seconds + 0.5,
            ):
                for max_tokens in (
                    max(40, seed.max_new_tokens - 16),
                    seed.max_new_tokens,
                    min(112, seed.max_new_tokens + 16),
                ):
                    for punctuation in (0, 1):
                        configs.add(
                            TuneConfig(
                                chunk_seconds=round(chunk, 2),
                                overlap_seconds=round(overlap, 2),
                                max_new_tokens=int(max_tokens),
                                punctuation=punctuation,
                            )
                        )
    return sorted(configs, key=lambda item: (item.chunk_seconds, item.overlap_seconds, item.max_new_tokens, item.punctuation))


def token_count(text: str) -> int:
    return len([token for token in re.split(r"\s+", text) if token])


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


def hangul_ratio(text: str) -> float:
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    return sum(1 for ch in chars if re.match(r"[가-힣]", ch)) / len(chars)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


PARTICLE_RE = re.compile(r"[가-힣]+(은|는|이|가|을|를|에|의|도|만|과|와|로|으로|에서|에게|한테|부터|까지)$")
PREDICATE_RE = re.compile(
    r"[가-힣]+(다|요|죠|네|까|니다|입니다|어요|아요|해요|했어요|됐다|됩니다|있다|없다|있어요|없어요|같아요|거든요)$"
)


def sentence_tail_ratio(lines: list[str]) -> float:
    if not lines:
        return 0.0
    hits = 0
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if re.search(r"[.!?]$|[다요죠네까]$", text):
            hits += 1
            continue
        last_token = re.split(r"\s+", text)[-1]
        if PREDICATE_RE.fullmatch(last_token):
            hits += 1
    return hits / len(lines)


def particle_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return sum(1 for token in tokens if PARTICLE_RE.fullmatch(token)) / len(tokens)


def predicate_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return sum(1 for token in tokens if PREDICATE_RE.fullmatch(token)) / len(tokens)


def line_length_score(lines: list[str]) -> float:
    if not lines:
        return 0.0
    values = []
    for line in lines:
        count = token_count(line)
        if count == 0:
            continue
        if 4 <= count <= 22:
            values.append(1.0)
        elif 2 <= count <= 30:
            values.append(0.7)
        else:
            values.append(0.25)
    return sum(values) / len(values) if values else 0.0


def fragment_ratio(lines: list[str]) -> float:
    if not lines:
        return 1.0
    fragments = 0
    for line in lines:
        stripped = line.strip()
        if token_count(stripped) < 3 and not re.search(r"[.!?]$|[다요죠네까]$", stripped):
            fragments += 1
    return fragments / len(lines)


def token_count_score(tokens: list[str]) -> float:
    count = len(tokens)
    if 10 <= count <= 70:
        return 1.0
    if 6 <= count <= 90:
        return 0.7
    if 3 <= count <= 120:
        return 0.4
    return 0.1


def context_score(candidate_text: str, candidate_lines: list[str], language: str) -> dict[str, float]:
    tokens = [token for token in re.split(r"\s+", candidate_text) if token]
    candidate_quality = quality_metrics(candidate_text, language)
    hangul = hangul_ratio(candidate_text)
    particles = particle_ratio(tokens)
    predicates = predicate_ratio(tokens)
    tail_ratio = sentence_tail_ratio(candidate_lines)
    line_score = line_length_score(candidate_lines)
    fragments = fragment_ratio(candidate_lines)
    token_score = token_count_score(tokens)

    fluency_bonus = clamp01(
        0.6
        + candidate_quality["unique_ratio"] * 0.25
        - candidate_quality["immediate_repeat_ratio"] * 2.2
        - max(0.0, candidate_quality["ascii_ratio"] - 0.2) * 0.9
        - max(0.0, candidate_quality["max_token_ratio"] - 0.2) * 0.8
        - min(candidate_quality["adjacent_repeat_hits"], 5.0) * 0.07
    )

    score = 100.0 * (
        (hangul * 0.18)
        + (tail_ratio * 0.18)
        + (particles * 0.14)
        + (predicates * 0.12)
        + (line_score * 0.12)
        + (token_score * 0.10)
        + (fluency_bonus * 0.10)
        + ((1.0 - fragments) * 0.06)
    )

    return {
        "proxy_score": score,
        "hangul_ratio": hangul,
        "sentence_tail_ratio": tail_ratio,
        "particle_ratio": particles,
        "predicate_ratio": predicates,
        "line_length_score": line_score,
        "token_count_score": token_score,
        "fluency_bonus": fluency_bonus,
        "fragment_ratio": fragments,
        "candidate_tokens": float(len(tokens)),
    }


def run_one(
    python_path: Path,
    script_path: Path,
    model_source: str,
    config: TuneConfig,
    audio_path: Path,
    out_md: Path,
    language: str,
    ffmpeg_filter: str,
    filtered_cache_dir: Path | None,
) -> tuple[int, float]:
    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TQDM_DISABLE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "COHERE_CHUNK_SECONDS": str(config.chunk_seconds),
            "COHERE_CHUNK_OVERLAP_SECONDS": str(config.overlap_seconds),
            "COHERE_RETRY_CHUNK_SECONDS": str(config.retry_chunk_seconds),
            "COHERE_RETRY_CHUNK_OVERLAP_SECONDS": str(config.retry_overlap_seconds),
            "COHERE_RETRY_MAX_NEW_TOKENS": str(config.retry_max_new_tokens),
            "COHERE_BATCH_SIZE": str(config.batch_size),
        }
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    processed_audio = audio_path
    if ffmpeg_filter.strip():
        if filtered_cache_dir is not None:
            filtered_cache_dir.mkdir(parents=True, exist_ok=True)
            processed_audio = filtered_cache_dir / f"{audio_path.stem}.filtered.wav"
        else:
            processed_audio = out_md.with_suffix(".filtered.wav")
        if not processed_audio.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-af",
                    ffmpeg_filter,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(processed_audio),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
    started = time.time()
    proc = subprocess.run(
        [
            str(python_path),
            str(script_path),
            str(processed_audio),
            str(out_md),
            model_source,
            language,
            str(config.max_new_tokens),
            str(config.punctuation),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return proc.returncode, time.time() - started


def evaluate_config(
    config: TuneConfig,
    clips: list[Path],
    candidate_root: Path,
    python_path: Path,
    script_path: Path,
    model_source: str,
    language: str,
    ffmpeg_filter: str,
    filtered_cache_dir: Path | None,
) -> dict:
    config_dir = candidate_root / config.slug
    clip_results = []
    elapsed_total = 0.0
    for clip_path in clips:
        out_md = config_dir / f"{clip_path.stem}_transcript_ko.md"
        rc, elapsed = run_one(
            python_path=python_path,
            script_path=script_path,
            model_source=model_source,
            config=config,
            audio_path=clip_path,
            out_md=out_md,
            language=language,
            ffmpeg_filter=ffmpeg_filter,
            filtered_cache_dir=filtered_cache_dir,
        )
        elapsed_total += elapsed
        if rc != 0:
            clip_results.append(
                {
                    "clip": str(clip_path),
                    "returncode": rc,
                    "elapsed_sec": elapsed,
                    "proxy_score": 0.0,
                }
            )
            continue

        candidate_text = normalize_text(read_transcript(out_md))
        candidate_lines = read_markdown_lines(out_md)
        score = context_score(candidate_text, candidate_lines, language)
        clip_results.append(
            {
                "clip": str(clip_path),
                "candidate": str(out_md),
                "returncode": rc,
                "elapsed_sec": elapsed,
                **score,
            }
        )

    successful = [item for item in clip_results if item.get("returncode") == 0]
    average_proxy = (
        sum(item["proxy_score"] for item in successful) / len(successful)
        if successful
        else 0.0
    )
    return {
        "config": asdict(config),
        "slug": config.slug,
        "elapsed_sec": elapsed_total,
        "average_proxy_score": average_proxy,
        "clip_results": clip_results,
    }


def rank_results(results: list[dict]) -> list[dict]:
    return sorted(
        results,
        key=lambda item: (
            item["average_proxy_score"],
            -item["elapsed_sec"],
        ),
        reverse=True,
    )


def write_report(path: Path, top_results: list[dict], full_result: dict | None, target_proxy: float) -> None:
    lines = [
        "# Cohere Long-Form Tuning Report",
        "",
        f"- target_proxy_score={target_proxy:.1f}",
        "- note: proxy score is a context/fluency heuristic from the generated markdown, not absolute accuracy",
        "",
        "## Top Configs",
        "",
    ]
    for idx, item in enumerate(top_results[:10], start=1):
        cfg = item["config"]
        lines.append(
            f"{idx}. chunk={cfg['chunk_seconds']}s overlap={cfg['overlap_seconds']}s "
            f"max_tokens={cfg['max_new_tokens']} punctuation={cfg['punctuation']} "
            f"proxy={item['average_proxy_score']:.2f} elapsed={item['elapsed_sec']:.2f}s"
        )

    if full_result is not None:
        cfg = full_result["config"]
        lines.extend(
            [
                "",
                "## Full Run",
                "",
                f"- chunk={cfg['chunk_seconds']}s overlap={cfg['overlap_seconds']}s max_tokens={cfg['max_new_tokens']} punctuation={cfg['punctuation']}",
                f"- transcript={full_result['candidate']}",
                f"- proxy_score={full_result['proxy_score']:.2f}",
                f"- sentence_tail_ratio={full_result['sentence_tail_ratio']:.4f}",
                f"- particle_ratio={full_result['particle_ratio']:.4f}",
                f"- elapsed_sec={full_result['elapsed_sec']:.2f}",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    project_root = Path(args.project_root).expanduser().resolve()
    clip_dir = Path(args.clip_dir).expanduser().resolve()
    full_audio = Path(args.audio).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    python_path = project_root / ".venv_cohere/bin/python"
    script_path = project_root / "scripts/cohere_transcribe.py"
    model_source = str(project_root / "models/cohere-transcribe-03-2026")
    if not python_path.exists():
        raise FileNotFoundError(f"Missing python runtime: {python_path}")
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    clips = sorted_clips(clip_dir)
    filtered_cache_dir = out_dir / "_filtered_cache"
    coarse_results = []
    for config in build_coarse_configs():
        result = evaluate_config(
            config=config,
            clips=clips,
            candidate_root=out_dir / "clips",
            python_path=python_path,
            script_path=script_path,
            model_source=model_source,
            language=args.language,
            ffmpeg_filter=args.ffmpeg_filter,
            filtered_cache_dir=filtered_cache_dir,
        )
        coarse_results.append(result)
        print(
            f"[coarse] {config.slug} proxy={result['average_proxy_score']:.2f} elapsed={result['elapsed_sec']:.2f}s",
            flush=True,
        )
        if result["average_proxy_score"] >= args.target_proxy:
            break

    ranked = rank_results(coarse_results)
    if ranked[0]["average_proxy_score"] < args.target_proxy:
        refined_results = []
        seeds = [TuneConfig(**item["config"]) for item in ranked[:3]]
        for config in build_refined_configs(seeds):
            result = evaluate_config(
                config=config,
                clips=clips,
                candidate_root=out_dir / "clips_refined",
                python_path=python_path,
                script_path=script_path,
                model_source=model_source,
                language=args.language,
                ffmpeg_filter=args.ffmpeg_filter,
                filtered_cache_dir=filtered_cache_dir,
            )
            refined_results.append(result)
            print(
                f"[refine] {config.slug} proxy={result['average_proxy_score']:.2f} elapsed={result['elapsed_sec']:.2f}s",
                flush=True,
            )
            if result["average_proxy_score"] >= args.target_proxy:
                break
        ranked = rank_results(coarse_results + refined_results)

    best = ranked[0]
    best_config = TuneConfig(**best["config"])
    full_out = out_dir / "best_full" / f"{full_audio.stem}_transcript_ko.md"
    rc, elapsed = run_one(
        python_path=python_path,
        script_path=script_path,
        model_source=model_source,
        config=best_config,
        audio_path=full_audio,
        out_md=full_out,
        language=args.language,
        ffmpeg_filter=args.ffmpeg_filter,
        filtered_cache_dir=filtered_cache_dir,
    )
    full_result = None
    if rc == 0:
        candidate_text = normalize_text(read_transcript(full_out))
        candidate_lines = read_markdown_lines(full_out)
        full_result = {
            "config": asdict(best_config),
            "candidate": str(full_out),
            "elapsed_sec": elapsed,
            **context_score(candidate_text, candidate_lines, args.language),
        }

    summary = {
        "target_proxy_score": args.target_proxy,
        "best_config": asdict(best_config),
        "best_clip_proxy_score": best["average_proxy_score"],
        "full_result": full_result,
        "ranked_results": ranked,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuning_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(out_dir / "tuning_report.md", ranked, full_result, args.target_proxy)

    print(json.dumps(summary["best_config"], ensure_ascii=False), flush=True)
    if full_result is not None:
        print(f"best_full_proxy={full_result['proxy_score']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
