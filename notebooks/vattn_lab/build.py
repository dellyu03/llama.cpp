"""baseline worktree 준비와 CMake 빌드."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from . import config
from .config import Variant

TOOLS = ("llama-completion", "llama-bench", "llama-perplexity", "llama-server")
TEST_TARGETS = ("test-alloc", "test-backend-ops")


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def git_head(src: Path) -> str:
    out = subprocess.run(["git", "-C", str(src), "log", "-1", "--format=%h %s"],
                         capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + (" (+uncommitted changes)" if dirty else "")


def ensure_baseline_worktree(ref: str = config.BASELINE_REF, dest: Path = config.BASELINE_SRC) -> Path:
    """구현 중인 포크(llama.cpp)에서 기준 커밋을 별도 worktree로 꺼낸다.

    같은 저장소를 공유하므로 추가 clone이 필요 없고, 포크에서 작업 중인 변경과 섞이지 않는다.
    """
    if (dest / "CMakeLists.txt").exists():
        print(f"baseline worktree 있음: {dest} @ {git_head(dest)}")
        return dest
    sh(["git", "-C", config.LLAMA_DIR, "worktree", "add", "--detach", dest, ref])
    return dest


def build(variant: Variant | str, targets: tuple[str, ...] = TOOLS, *, tests: bool = False,
          cmake_args: tuple[str, ...] = (), jobs: int | None = None) -> None:
    if isinstance(variant, str):
        variant = config.VARIANTS[variant]
    if not shutil.which("cmake"):
        raise RuntimeError("cmake가 없습니다: sudo apt install -y build-essential cmake git")
    sh(["cmake", "-S", variant.src, "-B", variant.build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=ON",
        f"-DLLAMA_BUILD_TESTS={'ON' if tests else 'OFF'}",
        *cmake_args])
    all_targets = (*targets, *(TEST_TARGETS if tests else ()))
    sh(["cmake", "--build", variant.build_dir, "--config", "Release",
        "-j", str(jobs or os.cpu_count() or 4), "--target", *all_targets])
    print(f"[{variant.name}] {git_head(variant.src)}")


def download_model(repo_file: tuple[str, str] = config.DEFAULT_MODEL) -> Path:
    from huggingface_hub import hf_hub_download

    repo, filename = repo_file
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=config.MODELS_DIR))


def download_wikitext() -> Path:
    """llama.cpp/scripts/get-wikitext-2.sh 와 같은 데이터."""
    path = config.wikitext_path()
    if path.exists():
        return path
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    sh(["sh", config.LLAMA_DIR / "scripts" / "get-wikitext-2.sh"], cwd=config.DATA_DIR)
    return path
