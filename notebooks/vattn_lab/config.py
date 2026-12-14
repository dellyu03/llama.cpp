"""실험 공통 설정.

모든 값은 환경 변수로 덮어쓸 수 있습니다.

| 환경 변수            | 기본값                                  |
|---------------------|----------------------------------------|
| VATTN_LLAMA_DIR     | <repo>/llama.cpp  (구현 중인 포크)       |
| VATTN_BASELINE_REF  | 3b4d6ab3f  (수정 전 기준 커밋)           |
| VATTN_BASELINE_SRC  | notebooks/.llama-baseline (git worktree) |
| VATTN_MODEL         | notebooks/models/<DEFAULT_MODEL 파일명>  |
| VATTN_THREADS       | CPU 코어 수                              |
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]  # notebooks/
REPO_DIR = LAB_DIR.parent
LLAMA_DIR = Path(os.environ.get("VATTN_LLAMA_DIR", REPO_DIR / "llama.cpp"))

BASELINE_REF = os.environ.get("VATTN_BASELINE_REF", "3b4d6ab3f")
BASELINE_SRC = Path(os.environ.get("VATTN_BASELINE_SRC", LAB_DIR / ".llama-baseline"))

MODELS_DIR = LAB_DIR / "models"
DATA_DIR = LAB_DIR / "data"
RESULTS_DIR = Path(os.environ.get("VATTN_RESULTS_DIR", LAB_DIR / "results"))

# 기본 실험 모델: VM에서도 돌릴 수 있는 크기.
# Llama-3.2-1B: 16 layers x 8 KV heads x 64 dim x (K+V) x f16 = 토큰당 KV 32KiB → 32K 컨텍스트에서 1GiB
# 팀 가이드의 Llama-3-8B(토큰당 128KiB) 수치를 재현하려면 LLAMA3_8B로 바꾸세요.
LLAMA32_1B = ("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
LLAMA3_8B = ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")
DEFAULT_MODEL = LLAMA32_1B

THREADS = int(os.environ.get("VATTN_THREADS", os.cpu_count() or 4))

# 모든 실험에 같은 조건을 쓰기 위한 고정값
SEED = 42
REPS = 5  # 발표 자료: 5회 반복 후 중앙값·편차 비교
SHORT_PROMPT = "Explain in one sentence what a page fault is."


@dataclass(frozen=True)
class Variant:
    """비교 대상 빌드 하나.

    env: 실행 시 추가할 환경 변수. 요구 페이징 버퍼를 환경 변수/옵션으로 켜는 방식으로
         구현했다면 여기에 넣고, 별도 빌드로만 구분한다면 비워 둡니다.
    args: 모든 실행에 덧붙일 CLI 인자 (예: 새 버퍼를 켜는 플래그)
    """

    name: str
    src: Path
    env: dict[str, str] = field(default_factory=dict)
    args: tuple[str, ...] = ()

    @property
    def build_dir(self) -> Path:
        return self.src / "build"

    def bin(self, tool: str) -> Path:
        return self.build_dir / "bin" / tool


VARIANTS: dict[str, Variant] = {
    # 수정 전 llama.cpp: aligned_malloc + clear(0) 전체 0 기록
    "baseline": Variant("baseline", BASELINE_SRC),
    # 구현 중인 포크: mmap + 요구 페이징 + madvise(MADV_DONTNEED)
    # KV 캐시를 CPU_Lazy 버퍼 타입으로 할당 (업스트림 제안 버전의 CLI 옵션)
    # 주의: llama-bench는 공통 인자 파서를 쓰지 않아 이 옵션을 받지 못함
    "vattn": Variant("vattn", LLAMA_DIR, env={}, args=("--kv-lazy-alloc",)),
}


def model_path() -> Path:
    if p := os.environ.get("VATTN_MODEL"):
        return Path(p)
    return MODELS_DIR / DEFAULT_MODEL[1]


def wikitext_path() -> Path:
    return DATA_DIR / "wikitext-2-raw" / "wiki.test.raw"
