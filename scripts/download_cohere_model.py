#!/usr/bin/env python3
import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def flatten_exception_messages(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        if text:
            parts.append(text)
        current = current.__cause__ or current.__context__
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Cohere Transcribe snapshot for offline use")
    parser.add_argument(
        "--repo-id",
        default="CohereLabs/cohere-transcribe-03-2026",
        help="Hugging Face repo id",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Target directory to store the snapshot",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"),
        help="Optional Hugging Face token",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    target_dir = Path(args.local_dir or (project_root / "models" / "cohere-transcribe-03-2026")).expanduser().resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        path = snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
            token=args.token,
        )
        print(path)
        return 0
    except Exception as exc:
        if target_dir.exists() and not (target_dir / "config.json").exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        msg = str(exc).strip()
        detailed = flatten_exception_messages(exc)
        lowered = detailed.lower()
        if "public gated repositories" in lowered or "canreadgatedrepos" in lowered:
            print(
                "다운로드 실패: 현재 토큰은 fine-grained 토큰이지만 public gated repo 읽기 권한이 없습니다. "
                "Hugging Face 토큰 설정에서 public gated repository 읽기 권한을 켜거나 read 토큰으로 다시 로그인하세요.",
                file=sys.stderr,
            )
        elif "gated repo" in lowered or "401 client error" in lowered or "access to model" in lowered:
            print(
                "다운로드 실패: gated repo 인증이 필요합니다. Hugging Face에서 접근 승인 후 HF_TOKEN 또는 huggingface-cli login을 설정하세요.",
                file=sys.stderr,
            )
        print(f"{type(exc).__name__}: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
