"""llama.cpp CPU KV 캐시 요구 페이징 버퍼 실험용 헬퍼.

- config   : 경로, 비교할 빌드(variant), 모델 위치
- procmem  : /proc 기반 메모리·page fault 측정과 샘플러
- runner   : llama.cpp 도구 실행 + 측정, cgroup 메모리 제한, 서버 실행
- build    : baseline worktree 준비와 CMake 빌드
- analysis : 반복 실행 요약, 결과 저장, 그래프
"""

from . import analysis, build, config, procmem, runner  # noqa: F401
from .config import VARIANTS, model_path  # noqa: F401
from .runner import completion_args, run_measured  # noqa: F401
