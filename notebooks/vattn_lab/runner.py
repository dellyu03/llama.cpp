"""llama.cpp 도구를 실행하면서 메모리를 측정한다."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from . import config
from .config import Variant
from .procmem import Sampler, require_linux

MiB = 1 << 20
GiB = 1 << 30

# llama.cpp 로그 (src/llama-kv-cache.cpp, src/llama-context.cpp)
KV_TOTAL_RE = re.compile(r"llama_kv_cache:\s+size =\s+([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers")
KV_BUF_RE = re.compile(r"llama_kv_cache:\s+(\S+) KV buffer size =\s+([\d.]+) MiB")
COMPUTE_RE = re.compile(r"(\S+) compute buffer size =\s+([\d.]+) MiB")
MODEL_BUF_RE = re.compile(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB")
EVAL_RE = re.compile(r"(?:llama_perf_context_print|common_perf_print):\s+eval time =\s+([\d.]+) ms /\s+(\d+) runs.*?([\d.]+) tokens per second")
PEVAL_RE = re.compile(r"(?:llama_perf_context_print|common_perf_print): prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens.*?([\d.]+) tokens per second")

# 시계열에 표시할 단계 (로그 패턴이 처음 나온 시각)
EVENT_PATTERNS: dict[str, re.Pattern] = {
    "kv_alloc": KV_BUF_RE,                         # KV 버퍼 할당 (+ clear(0))
    "generate": re.compile(r"\bgenerate: n_ctx"),   # llama-completion 생성 시작
    "perf": re.compile(r"llama_perf_context_print|common_perf_print"),  # 종료 직전
}


def completion_args(ctx: int, n_predict: int, prompt: str = config.SHORT_PROMPT, *,
                    model: Path | None = None, threads: int | None = None,
                    ignore_eos: bool = True, extra: tuple[str, ...] = ()) -> list[str]:
    """llama-completion 고정 인자. 모든 비교에서 같은 조건을 쓰기 위해 한곳에서 만든다."""
    args = [
        "-m", str(model or config.model_path()),
        "-c", str(ctx),
        "-n", str(n_predict),
        "-p", prompt,
        "-t", str(threads or config.THREADS),
        "-ngl", "0",               # CPU 전용
        "--fit", "off",            # 남은 메모리에 맞춰 컨텍스트를 자동 조정하지 않음
        "--temp", "0", "--seed", str(config.SEED),
        "-no-cnv", "--no-display-prompt", "--no-warmup",
        "-lv", "4",                # KV 버퍼 할당 로그(INFO)를 받기 위해 필요
    ]
    if ignore_eos:
        args.append("--ignore-eos")  # 생성 토큰 수를 n_predict로 고정
    return args + list(extra)


def cgroup_wrap(cmd: list[str], mem_limit: int) -> list[str]:
    """systemd-run --user --scope 로 메모리 한도를 건다 (cgroup v2).

    --scope 모드는 systemd-run이 명령을 exec하므로 PID가 유지되어 /proc 측정이 그대로 된다.
    MemorySwapMax=0: 스왑으로 빠져 한도를 우회하지 않도록 한다.
    """
    if not shutil.which("systemd-run"):
        raise RuntimeError("systemd-run이 없습니다. cgroup 메모리 제한 실험은 systemd가 있는 Linux에서 실행하세요.")
    return ["systemd-run", "--user", "--scope", "--quiet",
            "-p", f"MemoryMax={mem_limit}", "-p", "MemorySwapMax=0", "--", *cmd]


@dataclass
class RunResult:
    variant: str
    cmd: list[str]
    returncode: int
    wall_s: float
    stdout: str
    stderr: str
    samples: pd.DataFrame
    events: dict[str, float] = field(default_factory=dict)
    kv_buffers: dict[str, int] = field(default_factory=dict)  # 버퍼 이름 → 바이트
    kv_cells: int | None = None
    compute_buffers: dict[str, int] = field(default_factory=dict)
    model_buffers: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def killed(self) -> bool:
        """SIGKILL로 끝남 = cgroup OOM killer (또는 타임아웃)."""
        return self.returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)

    @property
    def kv_cpu_bytes(self) -> int:
        return sum(v for k, v in self.kv_buffers.items() if k.upper().startswith("CPU"))

    def perf(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if m := EVAL_RE.search(self.stderr):
            out |= {"eval_ms": float(m[1]), "eval_runs": int(m[2]), "eval_tps": float(m[3])}
        if m := PEVAL_RE.search(self.stderr):
            out |= {"prompt_ms": float(m[1]), "prompt_tokens": int(m[2]), "prompt_tps": float(m[3])}
        return out

    def at_event(self, name: str, col: str = "RssAnon", after: float = 0.0) -> float | None:
        """단계 직후(after초) 시점의 측정값. 예: KV 할당 직후 RssAnon."""
        if name not in self.events or self.samples.empty:
            return None
        s = self.samples[self.samples.t >= self.events[name] + after]
        return float(s[col].iloc[0]) if len(s) and col in s else None

    def summary(self) -> dict:
        s = self.samples
        peak = lambda c: float(s[c].max()) if c in s and len(s) else None  # noqa: E731
        last = lambda c: float(s[c].iloc[-1]) if c in s and len(s) else None  # noqa: E731
        return {
            "variant": self.variant,
            "returncode": self.returncode,
            "ok": self.ok,
            "killed": self.killed,
            "wall_s": self.wall_s,
            "kv_cpu_mib": self.kv_cpu_bytes / MiB,
            "kv_cells": self.kv_cells,
            "compute_mib": sum(self.compute_buffers.values()) / MiB,
            "model_anon_mib": sum(v for k, v in self.model_buffers.items() if "Mapped" not in k) / MiB,
            "peak_VmSize": peak("VmSize"),
            "peak_VmRSS": peak("VmRSS"),
            "peak_RssAnon": peak("RssAnon"),
            "peak_RssFile": peak("RssFile"),
            "peak_kv_map_rss": peak("kv_map_rss"),
            "kv_map_size": peak("kv_map_size"),
            "RssAnon_after_kv_alloc": self.at_event("kv_alloc"),
            "minflt": last("minflt"),
            "majflt": last("majflt"),
            **self.perf(),
        }


class MeasuredProcess:
    """프로세스를 띄우고, stdout/stderr를 읽으며, 끝날 때까지 메모리를 샘플링한다."""

    def __init__(self, variant: Variant, tool: str, args: list[str], *, mem_limit: int | None = None,
                 interval: float = 0.05, smaps_every: int = 4, extra_env: dict | None = None,
                 echo: bool = False):
        require_linux()
        exe = variant.bin(tool)
        if not exe.exists():
            raise FileNotFoundError(f"{exe} 가 없습니다. 00_setup 노트북에서 '{variant.name}'을 빌드하세요.")
        self.variant = variant
        self.cmd = [str(exe), *args, *variant.args]
        if mem_limit:
            self.cmd = cgroup_wrap(self.cmd, mem_limit)
        self.env = {**os.environ, **variant.env, **(extra_env or {})}
        self.interval, self.smaps_every, self.echo = interval, smaps_every, echo

        self.events: dict[str, float] = {}
        self.kv_buffers: dict[str, int] = {}
        self.kv_sizes: list[int] = []  # Sampler와 공유
        self.kv_cells: int | None = None
        self.compute_buffers: dict[str, int] = {}
        self.model_buffers: dict[str, int] = {}
        self._out: list[str] = []
        self._err: list[str] = []

    def start(self) -> "MeasuredProcess":
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, env=self.env, text=True,
                                     errors="replace", bufsize=1)
        self.sampler = Sampler(self.proc.pid, self.interval, self.smaps_every, self.kv_sizes, self.t0)
        self.sampler.start()
        self._threads = [threading.Thread(target=self._read_err, daemon=True),
                         threading.Thread(target=self._read_out, daemon=True)]
        for t in self._threads:
            t.start()
        return self

    def _read_err(self) -> None:
        for line in self.proc.stderr:
            t = time.monotonic() - self.t0
            self._err.append(line)
            if self.echo:
                print(line, end="")
            for name, pat in EVENT_PATTERNS.items():
                if name not in self.events and pat.search(line):
                    self.events[name] = t
            if m := KV_BUF_RE.search(line):
                size = int(float(m[2]) * MiB)
                self.kv_buffers[m[1]] = self.kv_buffers.get(m[1], 0) + size
                self.kv_sizes.append(size)
            if m := KV_TOTAL_RE.search(line):
                self.kv_cells = int(m[2])
            if m := COMPUTE_RE.search(line):
                self.compute_buffers[m[1]] = int(float(m[2]) * MiB)
            if m := MODEL_BUF_RE.search(line):
                self.model_buffers[m[1]] = self.model_buffers.get(m[1], 0) + int(float(m[2]) * MiB)

    def _read_out(self) -> None:
        while chunk := self.proc.stdout.read(64):
            if "first_output" not in self.events:
                self.events["first_output"] = time.monotonic() - self.t0
            self._out.append(chunk)

    def wait(self, timeout: float | None = None) -> RunResult:
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        return self._finish()

    def stop(self, sig: int = signal.SIGINT, timeout: float = 30) -> RunResult:
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        return self.wait(timeout)

    def _finish(self) -> RunResult:
        wall = time.monotonic() - self.t0
        self.sampler.stop()
        self.sampler.join(timeout=5)
        for t in self._threads:
            t.join(timeout=5)
        return RunResult(self.variant.name, self.cmd, self.proc.returncode, wall,
                         "".join(self._out), "".join(self._err), self.sampler.frame(),
                         dict(self.events), dict(self.kv_buffers), self.kv_cells,
                         dict(self.compute_buffers), dict(self.model_buffers))


def run_measured(variant: Variant | str, tool: str, args: list[str], *, timeout: float = 1800,
                 **kw) -> RunResult:
    """한 번 실행하고 끝날 때까지 측정한다. kw는 MeasuredProcess 옵션 (mem_limit 등)."""
    if isinstance(variant, str):
        variant = config.VARIANTS[variant]
    return MeasuredProcess(variant, tool, args, **kw).start().wait(timeout)


# ---------------------------------------------------------------- llama-server

class Server:
    """llama-server를 띄워 동시 요청을 보내는 실험용. with 문으로 사용한다."""

    def __init__(self, variant: Variant | str, args: list[str], port: int = 18080, **kw):
        if isinstance(variant, str):
            variant = config.VARIANTS[variant]
        self.url = f"http://127.0.0.1:{port}"
        self.mp = MeasuredProcess(variant, "llama-server",
                                  ["--host", "127.0.0.1", "--port", str(port), *args], **kw)
        self.result: RunResult | None = None

    def __enter__(self) -> "Server":
        self.mp.start()
        self.wait_ready()
        return self

    def __exit__(self, *exc) -> None:
        self.result = self.mp.stop()

    def wait_ready(self, timeout: float = 300) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.mp.proc.poll() is not None:
                raise RuntimeError("llama-server가 종료됨:\n" + "".join(self.mp._err[-30:]))
            try:
                if requests.get(f"{self.url}/health", timeout=1).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server 준비 시간 초과")

    def mark(self, name: str) -> None:
        self.mp.events[name] = time.monotonic() - self.mp.t0

    def snapshot(self) -> dict:
        return self.mp.sampler.sample_once() or {}

    def complete(self, prompt: str, n_predict: int, **params) -> dict:
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "seed": config.SEED,
                "ignore_eos": True, "cache_prompt": False, **params}
        r = requests.post(f"{self.url}/completion", json=body, timeout=3600)
        r.raise_for_status()
        return r.json()
