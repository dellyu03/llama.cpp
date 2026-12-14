"""반복 실행 요약, 결과 저장, 그래프."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .runner import MiB, RunResult

VARIANT_COLORS = {"baseline": "#8a8f98", "vattn": "#2a7de1"}


def sweep(variants: Iterable[str], values: Iterable, run: Callable[[str, object], RunResult], *,
          reps: int = config.REPS, key: str = "x", keep_runs: bool = False,
          stop_on_fail: bool = False) -> tuple[pd.DataFrame, list[RunResult]]:
    """variant × values × reps 를 실행하고 summary 행을 모은다.

    실행 순서는 rep 바깥 → variant 안쪽으로 섞어, 시간에 따른 시스템 상태 변화가
    한 variant에만 몰리지 않게 한다.
    """
    rows, runs = [], []
    values = list(values)
    failed: set[tuple[str, object]] = set()
    for rep in range(reps):
        for v in values:
            for var in variants:
                if stop_on_fail and (var, v) in failed:
                    continue
                r = run(var, v)
                row = {key: v, "rep": rep, **r.summary()}
                rows.append(row)
                if keep_runs:
                    runs.append(r)
                if not r.ok:
                    failed.add((var, v))
                print(f"rep={rep} {key}={v} {var:8s} rc={r.returncode} "
                      f"peak RssAnon={row['peak_RssAnon'] / MiB if row['peak_RssAnon'] else float('nan'):.0f}MiB "
                      f"wall={r.wall_s:.1f}s")
    return pd.DataFrame(rows), runs


def add_kv_estimate(df: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    """KV 추정 RSS = RssAnon - (아주 작은 컨텍스트 실행의 RssAnon).

    KV, REPACK 가중치, compute 버퍼가 인접 익명 매핑으로 합쳐져 smaps로 KV만 분리할 수 없으므로,
    같은 variant의 바닥값(가중치 + 고정 버퍼)을 빼서 KV(+ 컨텍스트에 비례하는 버퍼) 몫을 추정한다.
    """
    base = floor.groupby("variant")[["peak_RssAnon", "RssAnon_after_kv_alloc"]].median()
    out = df.copy()
    out["anon_floor"] = out["variant"].map(base["peak_RssAnon"])
    out["kv_est"] = out["peak_RssAnon"] - out["anon_floor"]
    out["kv_est_after_alloc"] = out["RssAnon_after_kv_alloc"] - out["variant"].map(base["RssAnon_after_kv_alloc"])
    return out


def median_table(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """중앙값과 표준편차."""
    g = df.groupby(by)[cols]
    return g.median().add_suffix("_med").join(g.std().add_suffix("_std")).reset_index()


def save(df: pd.DataFrame, name: str, meta: dict | None = None) -> Path:
    """results/<name>.csv 와 실행 조건(<name>.meta.json)을 저장한다."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    info = {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": str(config.model_path()),
            "threads": config.THREADS, "seed": config.SEED, **(meta or {})}
    path.with_suffix(".meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    print(f"저장: {path}")
    return path


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(config.RESULTS_DIR / f"{name}.csv")


def plot_timeseries(runs: dict[str, RunResult], cols=("RssAnon",), ax=None,
                    events=("kv_alloc", "generate")):
    """variant별 메모리 시계열 (기본: RssAnon)."""
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    styles = ["-", "--", ":"]
    for name, r in runs.items():
        c = VARIANT_COLORS.get(name)
        for col, ls in zip(cols, styles):
            if col in r.samples:
                ax.plot(r.samples.t, r.samples[col] / MiB, ls, color=c, label=f"{name} {col}")
        for ev in events:
            if ev in r.events:
                ax.axvline(r.events[ev], color=c, alpha=0.3, lw=1)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("MiB")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return ax


def plot_by_variant(df: pd.DataFrame, x: str, y: str, ax=None, scale: float = MiB,
                    ylabel: str = "MiB", logx: bool = False):
    """x별 중앙값(선) + 개별 반복(점)."""
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    for name, g in df.groupby("variant"):
        c = VARIANT_COLORS.get(name)
        ax.scatter(g[x], g[y] / scale, color=c, alpha=0.3, s=12)
        med = g.groupby(x)[y].median() / scale
        ax.plot(med.index, med.values, "o-", color=c, label=name)
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel)
    ax.set_title(y)
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def use_korean_font() -> None:
    """그래프 한글 깨짐 방지 (설치된 폰트 중 첫 번째)."""
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic", "Malgun Gothic"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False
