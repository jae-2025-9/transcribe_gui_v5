# TranscribeGUI V5

macOS SwiftUI drag-and-drop frontend for Cohere Transcribe with `mlx-audio` on Apple Silicon, plus `whisper.cpp` fallback paths.

## Run

```bash
cd /Users/jaewon/coding_project/transcribe-gui-v5
swift run
```

Standalone 앱 번들 생성:

```bash
cd /Users/jaewon/coding_project/transcribe-gui-v5
./distribution/macos/build_app.sh
```

## Current Layout

- `v1`: 기존 Whisper 기반 앱 유지
- `v5`: Cohere + `mlx-audio` 기반 새 앱
- vendored runtime source: `/Users/jaewon/coding_project/transcribe-gui-v5/vendor/mlx-audio`
- dedicated runtime venv: `/Users/jaewon/coding_project/transcribe-gui-v5/.venv_cohere`

## Setup

런타임 설치:

```bash
cd /Users/jaewon/coding_project/transcribe-gui-v5
./scripts/setup_cohere_runtime.sh
```

오프라인 snapshot 다운로드:

```bash
cd /Users/jaewon/coding_project/transcribe-gui-v5
./.venv_cohere/bin/python ./scripts/download_cohere_model.py
```

다운로드가 성공하면 기본 탐색 경로는 아래 순서로 로컬 모델을 먼저 찾습니다.

- `/Users/jaewon/coding_project/transcribe-gui-v5/models/cohere-transcribe-03-2026`
- 현재 작업 디렉터리의 `models/cohere-transcribe-03-2026`
- Hugging Face cache snapshot
- 마지막 fallback: `CohereLabs/cohere-transcribe-03-2026`

## Runtime Notes

- 기본 모델: `CohereLabs/cohere-transcribe-03-2026`
- 기본 엔진: `mlx` 코드 슬롯이지만 실제 실행은 Cohere + `mlx-audio` 경로
- `hybrid`: Cohere + `whisper.cpp`
- `auto`: Cohere 실패 시 `whisper.cpp CPU` 폴백
- 출력 파일: `<stem>_transcript_<lang>.md`

## Current Status

- `mlx-audio` vendor checkout 준비 완료
- PR 605 Cohere ASR 코드 포함
- PR 616 성격의 PyTorch 제거 수정 반영 완료
- `v5` 빌드 완료
- `v1` SwiftUI 스켈레톤 기반 GUI 연결 완료
- `dist/macos/Transcribe Media.app`에 Cohere 모델 + `.venv_cohere` + vendor runtime 번들 완료
- `doctor` 통과

## Remaining Constraint

`CohereLabs/cohere-transcribe-03-2026`는 gated repo라서, 실제 오프라인 snapshot을 끝까지 받으려면 먼저 Hugging Face 접근 승인과 인증(`HF_TOKEN` 또는 `huggingface-cli login`)이 필요합니다.
