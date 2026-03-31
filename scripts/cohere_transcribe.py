#!/usr/bin/env python3
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FRAME_SAMPLES = 480
HOP_SAMPLES = 160
NO_SPACE_LANGS = {"ja", "zh"}


def emit_progress(pct: int) -> None:
    pct = max(0, min(99, int(pct)))
    print(f"__PROGRESS__:{pct}", flush=True)


def emit_detail(message: str) -> None:
    text = (message or "").strip()
    if text:
        print(f"__DETAIL__:{text}", flush=True)


def normalize_language(raw: str) -> str:
    value = (raw or "").strip().lower()
    if value in {"", "auto", "detect"}:
        return os.environ.get("COHERE_DEFAULT_LANGUAGE", "ko").strip().lower() or "ko"
    return value


def tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"\s+", (text or "").strip()) if token]


def normalize_token(token: str) -> str:
    lowered = token.lower().strip()
    return re.sub(r"^[^\w가-힣]+|[^\w가-힣]+$", "", lowered)


def collapse_adjacent_ngram_repetition(tokens: list[str], max_ngram: int = 12) -> list[str]:
    previous = None
    current = tokens
    while current != previous:
        previous = current
        reduced: list[str] = []
        i = 0
        while i < len(current):
            collapsed = False
            max_n = min(max_ngram, (len(current) - i) // 2)
            for n in range(max_n, 0, -1):
                phrase = current[i : i + n]
                j = i + n
                repeated = False
                while j + n <= len(current) and current[j : j + n] == phrase:
                    repeated = True
                    j += n
                if repeated:
                    reduced.extend(phrase)
                    i = j
                    collapsed = True
                    break
            if not collapsed:
                reduced.append(current[i])
                i += 1
        current = reduced
    return current


def strip_prefix_tokens(text: str, drop_count: int, language: str) -> str:
    tokens = tokenize(text)
    if drop_count <= 0 or not tokens:
        return clean_text(text, language)
    return clean_text(" ".join(tokens[drop_count:]), language)


def clean_text(text: str, language: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return ""

    tokens = tokenize(text)
    if not tokens:
        return ""

    tokens = collapse_adjacent_ngram_repetition(tokens)
    deduped: list[str] = []
    last_norm = None
    for token in tokens:
        norm = normalize_token(token)
        if norm and norm == last_norm:
            continue
        deduped.append(token)
        if norm:
            last_norm = norm

    text = " ".join(deduped)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    text = re.sub(r"([.!?])(?:\s*\1)+", r"\1", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"([가-힣A-Za-z0-9])\s+([,.!?])", r"\1\2", text)
    text = text.strip(" ,")

    if language in NO_SPACE_LANGS:
        text = re.sub(r"\s+", "", text)

    return text.strip()


def trim_prefix_overlap(previous: str, current: str, language: str, min_overlap: int = 3, max_overlap: int = 14) -> str:
    prev_tokens = tokenize(previous)
    curr_tokens = tokenize(current)
    if not prev_tokens or not curr_tokens:
        return current

    prev_norm = [normalize_token(token) for token in prev_tokens]
    curr_norm = [normalize_token(token) for token in curr_tokens]
    max_n = min(max_overlap, len(prev_norm), len(curr_norm))
    for size in range(max_n, min_overlap - 1, -1):
        if prev_norm[-size:] == curr_norm[:size]:
            return strip_prefix_tokens(current, size, language)
    return current


def count_adjacent_repeat_hits(tokens: list[str], max_ngram: int = 8) -> int:
    hits = 0
    for i in range(len(tokens)):
        max_n = min(max_ngram, (len(tokens) - i) // 2)
        for n in range(max_n, 0, -1):
            phrase = tokens[i : i + n]
            if tokens[i + n : i + (2 * n)] == phrase:
                hits += 1
                break
    return hits


def quality_metrics(text: str, language: str) -> dict[str, float]:
    tokens = tokenize(text)
    normalized = [normalize_token(token) for token in tokens]
    normalized = [token for token in normalized if token]

    if not normalized:
        return {
            "token_count": 0,
            "unique_ratio": 0.0,
            "immediate_repeat_ratio": 1.0,
            "max_token_ratio": 1.0,
            "adjacent_repeat_hits": 0.0,
            "ascii_ratio": 1.0,
            "score": -10.0,
        }

    unique_ratio = len(set(normalized)) / len(normalized)
    immediate_repeat_ratio = (
        sum(1 for idx in range(1, len(normalized)) if normalized[idx] == normalized[idx - 1])
        / max(1, len(normalized) - 1)
    )
    max_token_ratio = max(Counter(normalized).values()) / len(normalized)
    adjacent_repeat_hits = float(count_adjacent_repeat_hits(normalized))
    ascii_ratio = (
        sum(1 for token in normalized if re.fullmatch(r"[a-z0-9_./:+-]+", token))
        / len(normalized)
    )

    score = unique_ratio * 1.6
    score -= immediate_repeat_ratio * 2.4
    score -= max(0.0, max_token_ratio - 0.22) * 1.8
    score -= adjacent_repeat_hits * 0.09
    score -= ascii_ratio * (0.5 if language == "ko" else 0.15)
    score += min(len(normalized), 20) / 100.0
    if language == "ko" and re.search(r"[가-힣]", text):
        score += 0.2

    return {
        "token_count": float(len(normalized)),
        "unique_ratio": unique_ratio,
        "immediate_repeat_ratio": immediate_repeat_ratio,
        "max_token_ratio": max_token_ratio,
        "adjacent_repeat_hits": adjacent_repeat_hits,
        "ascii_ratio": ascii_ratio,
        "score": score,
    }


def should_retry(text: str, language: str) -> bool:
    metrics = quality_metrics(text, language)
    if metrics["token_count"] < 10:
        return False
    return (
        metrics["adjacent_repeat_hits"] > 0
        or metrics["immediate_repeat_ratio"] > 0.08
        or metrics["max_token_ratio"] > 0.24
        or (language == "ko" and metrics["ascii_ratio"] > 0.35)
    )


def choose_better_text(primary: str, fallback: str, language: str) -> str:
    primary_metrics = quality_metrics(primary, language)
    fallback_metrics = quality_metrics(fallback, language)
    return fallback if fallback_metrics["score"] > primary_metrics["score"] else primary


def frame_rms(audio: np.ndarray, frame: int = FRAME_SAMPLES, hop: int = HOP_SAMPLES) -> np.ndarray:
    if audio.shape[0] < frame:
        return np.array([float(np.sqrt(np.mean(audio * audio)) + 1e-8)], dtype=np.float32)
    values = []
    for start in range(0, audio.shape[0] - frame + 1, hop):
        window = audio[start : start + frame]
        values.append(float(np.sqrt(np.mean(window * window)) + 1e-8))
    return np.asarray(values, dtype=np.float32)


def compute_speech_threshold(audio: np.ndarray) -> float:
    rms = frame_rms(audio)
    nonzero = rms[rms > 1e-6]
    if nonzero.size == 0:
        return 0.003
    floor = float(np.quantile(nonzero, 0.2))
    median = float(np.quantile(nonzero, 0.5))
    scale = float(os.environ.get("COHERE_SPEECH_THRESHOLD_SCALE", "1.0"))
    return max(0.003, floor * 3.0 * scale, median * 0.2 * scale)


def keep_segment(audio: np.ndarray, threshold: float) -> bool:
    duration_s = audio.shape[0] / 16000.0
    if duration_s < 1.2:
        return True
    rms = frame_rms(audio)
    active_ratio = float(np.mean(rms >= threshold))
    mean_rms = float(np.mean(rms))
    return not (active_ratio < 0.04 and mean_rms < threshold * 0.9)


def smooth_activity(active: np.ndarray, fill_gap_frames: int, min_run_frames: int) -> np.ndarray:
    if active.size == 0:
        return active

    smoothed = active.astype(bool).copy()

    if fill_gap_frames > 0:
        idx = 0
        while idx < smoothed.size:
            if smoothed[idx]:
                idx += 1
                continue
            gap_start = idx
            while idx < smoothed.size and not smoothed[idx]:
                idx += 1
            gap_end = idx
            gap_len = gap_end - gap_start
            if (
                gap_start > 0
                and gap_end < smoothed.size
                and smoothed[gap_start - 1]
                and smoothed[gap_end]
                and gap_len <= fill_gap_frames
            ):
                smoothed[gap_start:gap_end] = True

    if min_run_frames > 1:
        cleaned = smoothed.copy()
        idx = 0
        while idx < cleaned.size:
            value = cleaned[idx]
            run_start = idx
            while idx < cleaned.size and cleaned[idx] == value:
                idx += 1
            run_len = idx - run_start
            if value and run_len < min_run_frames:
                cleaned[run_start:idx] = False
        smoothed = cleaned

    return smoothed


def choose_split_frame(rms: np.ndarray, target: int, radius: int, low: int, high: int) -> int:
    if low >= high:
        return high
    lo = max(low + 1, target - radius)
    hi = min(high - 1, target + radius)
    if lo >= hi:
        return min(max(target, low + 1), high - 1)
    window = rms[lo:hi]
    if window.size == 0:
        return min(max(target, low + 1), high - 1)
    return int(lo + int(np.argmin(window)))


def split_long_interval(
    start_sample: int,
    end_sample: int,
    rms: np.ndarray,
    max_seconds: float,
    min_seconds: float,
    radius_seconds: float,
) -> list[tuple[int, int]]:
    max_samples = max(int(max_seconds * 16000), FRAME_SAMPLES * 4)
    min_samples = max(int(min_seconds * 16000), FRAME_SAMPLES * 2)
    radius_frames = max(1, int(radius_seconds * 16000 / HOP_SAMPLES))

    intervals: list[tuple[int, int]] = []
    cursor = start_sample
    while end_sample - cursor > max_samples:
        target_sample = cursor + max_samples
        target_frame = min(len(rms) - 1, max(0, target_sample // HOP_SAMPLES))
        low_frame = max(0, (cursor + min_samples) // HOP_SAMPLES)
        high_frame = min(len(rms) - 1, (end_sample - min_samples) // HOP_SAMPLES)
        if low_frame >= high_frame:
            break
        split_frame = choose_split_frame(rms, target_frame, radius_frames, low_frame, high_frame)
        split_sample = min(end_sample - min_samples, max(cursor + min_samples, split_frame * HOP_SAMPLES))
        intervals.append((cursor, split_sample))
        cursor = split_sample
    intervals.append((cursor, end_sample))
    return intervals


def outer_segment_waveform(audio: np.ndarray, threshold: float) -> list[dict[str, float | int]]:
    if audio.size == 0:
        return []

    gap_seconds = float(os.environ.get("COHERE_OUTER_GAP_SECONDS", "0.28"))
    min_run_seconds = float(os.environ.get("COHERE_OUTER_MIN_RUN_SECONDS", "0.18"))
    min_segment_seconds = float(os.environ.get("COHERE_OUTER_MIN_SECONDS", "1.2"))
    max_segment_seconds = float(os.environ.get("COHERE_OUTER_MAX_SECONDS", "9.0"))
    split_radius_seconds = float(os.environ.get("COHERE_OUTER_SPLIT_RADIUS_SECONDS", "0.8"))
    pad_seconds = float(os.environ.get("COHERE_OUTER_PAD_SECONDS", "0.08"))

    rms = frame_rms(audio)
    active = rms >= threshold
    active = smooth_activity(
        active,
        fill_gap_frames=max(0, int(gap_seconds * 16000 / HOP_SAMPLES)),
        min_run_frames=max(1, int(min_run_seconds * 16000 / HOP_SAMPLES)),
    )

    intervals: list[tuple[int, int]] = []
    idx = 0
    while idx < active.size:
        if not active[idx]:
            idx += 1
            continue
        start_frame = idx
        while idx < active.size and active[idx]:
            idx += 1
        end_frame = idx
        start_sample = max(0, start_frame * HOP_SAMPLES - int(pad_seconds * 16000))
        end_sample = min(audio.shape[0], end_frame * HOP_SAMPLES + FRAME_SAMPLES + int(pad_seconds * 16000))
        intervals.extend(
            split_long_interval(
                start_sample=start_sample,
                end_sample=end_sample,
                rms=rms,
                max_seconds=max_segment_seconds,
                min_seconds=min_segment_seconds,
                radius_seconds=split_radius_seconds,
            )
        )

    merged: list[dict[str, float | int]] = []
    last_end = 0
    for start_sample, end_sample in intervals:
        start_sample = max(start_sample, last_end)
        if end_sample <= start_sample:
            continue
        duration_s = (end_sample - start_sample) / 16000.0
        if duration_s < min_segment_seconds * 0.55:
            continue
        merged.append(
            {
                "start": start_sample / 16000.0,
                "end": end_sample / 16000.0,
                "start_sample": start_sample,
                "end_sample": end_sample,
            }
        )
        last_end = end_sample

    if not merged:
        return [
            {
                "start": 0.0,
                "end": audio.shape[0] / 16000.0,
                "start_sample": 0,
                "end_sample": int(audio.shape[0]),
            }
        ]
    return merged


def configure_model(model, chunk_seconds: float, overlap_seconds: float, batch_size: int) -> None:
    model.config.max_audio_clip_s = float(chunk_seconds)
    model.config.overlap_chunk_second = float(overlap_seconds)
    model.config.batch_size = int(batch_size)


def transcribe_chunk(
    model,
    waveform: np.ndarray,
    language: str,
    punctuation: bool,
    max_tokens: int,
    batch_size: int,
    decoder: str,
) -> str:
    decoder = (decoder or "batched").strip().lower()
    if decoder == "transcribe":
        text = model.transcribe(
            language=language,
            audio_arrays=[waveform],
            sample_rates=[model.sample_rate],
            punctuation=punctuation,
            batch_size=batch_size,
            max_tokens=max_tokens,
        )[0]
        return clean_text(text, language)

    texts, _, _ = model._transcribe_waveforms_batched(  # noqa: SLF001
        [waveform],
        language=language,
        punctuation=punctuation,
        batch_size=batch_size,
        max_tokens=max_tokens,
    )
    return clean_text(texts[0], language)


def transcribe_with_generate(model, audio_path: str, language: str, punctuation: bool, max_tokens: int) -> tuple[str, list[dict[str, float | str]], int]:
    batch_size = int(os.environ.get("COHERE_BATCH_SIZE", "1"))
    result = model.generate(
        audio_path,
        language=language,
        punctuation=punctuation,
        batch_size=batch_size,
        max_tokens=max_tokens,
    )

    outputs: list[dict[str, float | str]] = []
    previous_text = ""
    for segment in result.segments:
        text = clean_text(str(segment.get("text", "")), language)
        if previous_text:
            text = trim_prefix_overlap(previous_text, text, language)
        text = clean_text(text, language)
        if not text:
            continue
        outputs.append(
            {
                "text": text,
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
            }
        )
        previous_text = text

    separator = "" if language in NO_SPACE_LANGS else " "
    final_text = separator.join(item["text"] for item in outputs if item["text"])
    return final_text.strip(), outputs, 0


def transcribe_long_form(model, audio_path: str, language: str, punctuation: bool, max_tokens: int) -> tuple[str, list[dict[str, float | str]], int]:
    inference_mode = os.environ.get("COHERE_INFERENCE_MODE", "custom").strip().lower()
    if inference_mode == "generate":
        return transcribe_with_generate(
            model,
            audio_path=audio_path,
            language=language,
            punctuation=punctuation,
            max_tokens=max_tokens,
        )

    primary_chunk_seconds = float(os.environ.get("COHERE_CHUNK_SECONDS", "18"))
    primary_overlap_seconds = float(os.environ.get("COHERE_CHUNK_OVERLAP_SECONDS", "2"))
    primary_batch_size = int(os.environ.get("COHERE_BATCH_SIZE", "1"))
    fallback_chunk_seconds = float(os.environ.get("COHERE_RETRY_CHUNK_SECONDS", "15"))
    fallback_overlap_seconds = float(os.environ.get("COHERE_RETRY_CHUNK_OVERLAP_SECONDS", "1.5"))
    fallback_batch_size = 1
    fallback_max_tokens = int(os.environ.get("COHERE_RETRY_MAX_NEW_TOKENS", str(min(max_tokens, 192))))
    primary_decoder = os.environ.get("COHERE_PRIMARY_DECODER", "batched")
    fallback_decoder = os.environ.get("COHERE_RETRY_DECODER", "transcribe")
    drop_low_energy = os.environ.get("COHERE_DROP_LOW_ENERGY", "1") != "0"
    always_second_pass = os.environ.get("COHERE_ALWAYS_SECOND_PASS", "0") == "1"
    segmentation_mode = os.environ.get("COHERE_SEGMENTATION_MODE", "prepare").strip().lower()

    configure_model(model, primary_chunk_seconds, primary_overlap_seconds, primary_batch_size)
    waveform = model._to_mono(audio_path)  # noqa: SLF001
    speech_threshold = compute_speech_threshold(waveform)
    dropped_segments = 0
    if segmentation_mode == "outer":
        filtered_segments = []
        filtered_meta = []
        for meta in outer_segment_waveform(waveform, speech_threshold):
            start_sample = int(meta["start_sample"])
            end_sample = int(meta["end_sample"])
            segment = waveform[start_sample:end_sample]
            if segment.size == 0:
                continue
            if drop_low_energy and not keep_segment(segment, speech_threshold):
                dropped_segments += 1
                continue
            filtered_segments.append(segment)
            filtered_meta.append(
                {
                    "start": float(meta["start"]),
                    "end": float(meta["end"]),
                }
            )
    else:
        segment_waveforms, segment_meta = model._prepare_segments([waveform])  # noqa: SLF001
        filtered_segments = []
        filtered_meta = []
        for segment, meta in zip(segment_waveforms, segment_meta):
            if not drop_low_energy or keep_segment(segment, speech_threshold):
                filtered_segments.append(segment)
                filtered_meta.append(meta)
            else:
                dropped_segments += 1

        if not filtered_segments:
            filtered_segments = segment_waveforms
            filtered_meta = segment_meta
            dropped_segments = 0

    outputs: list[dict[str, float | str]] = []
    previous_text = ""
    total_segments = len(filtered_segments)
    for idx, (segment, meta) in enumerate(zip(filtered_segments, filtered_meta), start=1):
        emit_detail(f"Cohere MLX 추론 중 ({idx}/{total_segments})")
        emit_progress(40 + int((54 * idx) / max(1, total_segments)))

        text = transcribe_chunk(
            model,
            segment,
            language=language,
            punctuation=punctuation,
            max_tokens=max_tokens,
            batch_size=primary_batch_size,
            decoder=primary_decoder,
        )

        if always_second_pass or should_retry(text, language):
            configure_model(model, fallback_chunk_seconds, fallback_overlap_seconds, fallback_batch_size)
            retry_text = transcribe_chunk(
                model,
                segment,
                language,
                punctuation,
                fallback_max_tokens,
                fallback_batch_size,
                fallback_decoder,
            )
            configure_model(model, primary_chunk_seconds, primary_overlap_seconds, primary_batch_size)
            text = choose_better_text(text, retry_text, language)

        if text:
            if previous_text:
                text = trim_prefix_overlap(previous_text, text, language)
            text = clean_text(text, language)
        if text:
            outputs.append(
                {
                    "text": text,
                    "start": float(meta["start"]),
                    "end": float(meta["end"]),
                }
            )
            previous_text = text

    separator = "" if language in NO_SPACE_LANGS else " "
    final_text = separator.join(item["text"] for item in outputs if item["text"])
    return final_text.strip(), outputs, dropped_segments


def write_markdown(text: str, segments: list[dict[str, float | str]], out_md: str) -> None:
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as handle:
        handle.write("# Transcript\n\n")
        if segments:
            for segment in segments:
                segment_text = str(segment.get("text", "")).strip()
                if segment_text:
                    handle.write(f"- {segment_text}\n")
        else:
            fallback = text.strip() or "(인식 결과 없음)"
            handle.write(f"- {fallback}\n")


def flatten_exception_messages(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).strip()
        if message:
            parts.append(message)
        current = current.__cause__ or current.__context__
    return " | ".join(parts)


def main() -> int:
    if len(sys.argv) != 7:
        print(
            "usage: cohere_transcribe.py <audio_wav> <out_md> <model_path_or_repo> <language> <max_new_tokens> <punctuation>",
            file=sys.stderr,
        )
        return 2

    audio_path = sys.argv[1]
    out_md = sys.argv[2]
    model_source = sys.argv[3]
    language = normalize_language(sys.argv[4])
    max_new_tokens = min(int(sys.argv[5]), 512)
    punctuation = sys.argv[6] == "1"

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        from mlx_audio.stt import load

        emit_progress(20)
        emit_detail("Cohere MLX 모델 로딩 중")
        model = load(model_source)

        emit_progress(30)
        emit_detail("오디오 청크 준비 중")
        text, segments, dropped_segments = transcribe_long_form(
            model,
            audio_path=audio_path,
            language=language,
            punctuation=punctuation,
            max_tokens=max_new_tokens,
        )

        if dropped_segments > 0:
            emit_detail(f"무음/저에너지 청크 {dropped_segments}개 제외")

        emit_progress(96)
        emit_detail("결과 저장 중")
        write_markdown(text, segments, out_md)
        emit_progress(99)
        return 0
    except Exception as exc:
        message = str(exc).strip()
        lowered = flatten_exception_messages(exc).lower()
        if "public gated repositories" in lowered or "canreadgatedrepos" in lowered:
            print(
                "현재 Hugging Face 토큰에는 public gated repo 읽기 권한이 없습니다. "
                "토큰 권한을 수정하거나 read 토큰으로 다시 로그인한 뒤 다시 시도해주세요.",
                file=sys.stderr,
            )
        elif "gated repo" in lowered or "cannot access gated repo" in lowered or "401 client error" in lowered:
            print(
                "Cohere 모델 접근이 차단되었습니다. 먼저 snapshot을 로컬에 내려받거나 Hugging Face 로그인 토큰을 설정해야 합니다.",
                file=sys.stderr,
            )
        elif "local path not found" in lowered:
            print(
                "로컬 Cohere 모델 폴더를 찾지 못했습니다. download_cohere_model.py로 snapshot을 먼저 받아주세요.",
                file=sys.stderr,
            )
        print(f"{type(exc).__name__}: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
