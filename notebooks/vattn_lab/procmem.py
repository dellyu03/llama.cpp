"""/proc 기반 프로세스 메모리 측정.

- VmSize  : 가상 주소 예약량 (예약 장부)
- VmRSS   : 실제 RAM 점유량 (= RssAnon + RssFile + RssShmem)
- RssAnon : 익명 메모리 RSS. KV 캐시는 익명 메모리이므로 이 값이 핵심 지표
- RssFile : 파일 매핑 RSS. 모델 가중치(mmap된 GGUF)가 여기에 잡힘
- minflt/majflt : 누적 page fault 횟수 (/proc/<pid>/stat 10, 12번째 필드)
- kv_map_rss : KV 버퍼에 해당하는 익명 매핑의 Rss (/proc/<pid>/smaps)
"""

from __future__ import annotations

import os
import platform
import re
import threading
import time
from dataclasses import dataclass

import pandas as pd

STATUS_KEYS = ("VmSize", "VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem")
_MAP_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+\S+\s+\S+\s+\d+\s*(.*)$")


def require_linux() -> None:
    if platform.system() != "Linux":
        raise RuntimeError(
            "이 측정은 /proc 이 있는 Linux에서만 동작합니다. "
            "macOS라면 Linux VM 안에서 노트북을 실행하세요."
        )


def read_status(pid: int | str = "self") -> dict[str, int]:
    """/proc/<pid>/status 에서 메모리 항목을 바이트 단위로 읽는다."""
    out: dict[str, int] = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            key, _, val = line.partition(":")
            if key in STATUS_KEYS:
                out[key] = int(val.split()[0]) * 1024
    return out


def read_faults(pid: int | str = "self") -> tuple[int, int]:
    """(minflt, majflt). comm에 공백이 있을 수 있으므로 마지막 ')' 뒤부터 센다."""
    with open(f"/proc/{pid}/stat") as f:
        data = f.read()
    rest = data[data.rindex(")") + 2 :].split()
    # rest[0]은 3번째 필드(state) → n번째 필드는 rest[n-3]
    return int(rest[10 - 3]), int(rest[12 - 3])


@dataclass(frozen=True)
class Mapping:
    start: int
    size: int
    rss: int
    perms: str
    path: str

    @property
    def anonymous(self) -> bool:
        return self.path == "" or self.path.startswith("[anon")


def read_mappings(pid: int | str = "self", min_size: int = 0) -> list[Mapping]:
    """/proc/<pid>/smaps 에서 min_size 이상인 매핑과 각 매핑의 Rss를 읽는다."""
    maps: list[Mapping] = []
    cur: dict | None = None

    def flush():
        if cur and cur["size"] >= min_size:
            maps.append(Mapping(cur["start"], cur["size"], cur["rss"], cur["perms"], cur["path"]))

    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            m = _MAP_HEADER.match(line)
            if m:
                flush()
                start, end = int(m.group(1), 16), int(m.group(2), 16)
                cur = {"start": start, "size": end - start, "rss": 0,
                       "perms": m.group(3), "path": m.group(4).strip()}
            elif cur is not None and line.startswith("Rss:"):
                cur["rss"] = int(line.split()[1]) * 1024
    flush()
    return maps


def match_kv_mappings(maps: list[Mapping], kv_sizes: list[int], slack: int = 64 << 20) -> list[Mapping]:
    """KV 버퍼 크기에 맞는 익명 매핑을 찾는다.

    malloc/mmap 오버헤드 때문에 매핑이 버퍼보다 약간 클 수 있으므로,
    [kv, kv + slack] 범위에서 가장 작은 매핑을 고른다. 인접 매핑이 커널에서 합쳐지면
    다른 버퍼가 섞일 수 있으니 근사값으로 본다 (주 지표는 RssAnon).
    """
    picked: list[Mapping] = []
    pool = [m for m in maps if m.anonymous and "w" in m.perms]
    for kv in kv_sizes:
        cands = [m for m in pool if kv <= m.size <= kv + slack and m not in picked]
        if cands:
            picked.append(min(cands, key=lambda m: m.size))
    return picked


class Sampler(threading.Thread):
    """대상 프로세스가 끝날 때까지 주기적으로 메모리와 page fault를 기록한다."""

    def __init__(self, pid: int, interval: float = 0.05, smaps_every: int = 4,
                 kv_sizes: list[int] | None = None, t0: float | None = None):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.smaps_every = smaps_every
        self.kv_sizes = kv_sizes if kv_sizes is not None else []  # 로그 파서가 나중에 채움
        self.t0 = t0 if t0 is not None else time.monotonic()
        self.rows: list[dict] = []
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def sample_once(self, i: int = 0) -> dict | None:
        try:
            row = {"t": time.monotonic() - self.t0, **read_status(self.pid)}
            if "VmRSS" not in row:
                return None  # 좀비 상태: 메모리 항목이 사라짐
            row["minflt"], row["majflt"] = read_faults(self.pid)
            if self.smaps_every and self.kv_sizes and i % self.smaps_every == 0:
                # 인접 익명 매핑이 커널에서 합쳐지면 KV만 따로 찾을 수 없음 -> 그때는 기록하지 않음
                kv = match_kv_mappings(read_mappings(self.pid, min_size=1 << 20), list(self.kv_sizes))
                if len(kv) == len(self.kv_sizes):
                    row["kv_map_size"] = sum(m.size for m in kv)
                    row["kv_map_rss"] = sum(m.rss for m in kv)
            return row
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
            return None  # 프로세스 종료 중

    def run(self) -> None:
        i = 0
        while not self._halt.is_set():
            row = self.sample_once(i)
            if row is None:
                break
            self.rows.append(row)
            i += 1
            self._halt.wait(self.interval)

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        if "kv_map_rss" in df:
            df[["kv_map_rss", "kv_map_size"]] = df[["kv_map_rss", "kv_map_size"]].ffill()
        elif len(df):
            df["kv_map_rss"] = df["kv_map_size"] = float("nan")
        return df


def system_info() -> dict[str, str]:
    """실험 재현에 필요한 시스템 설정."""

    def read(p: str) -> str:
        try:
            return open(p).read().strip()
        except OSError:
            return "n/a"

    meminfo = read("/proc/meminfo").splitlines()
    mem_total = next((l.split(":")[1].strip() for l in meminfo if l.startswith("MemTotal")), "n/a")
    cpu = next((l.split(":")[1].strip() for l in read("/proc/cpuinfo").splitlines()
                if l.startswith("model name")), platform.processor())
    return {
        "kernel": platform.release(),
        "cpu": cpu,
        "cpus": str(os.cpu_count()),
        "mem_total": mem_total,
        "page_size": str(os.sysconf("SC_PAGE_SIZE")),
        "thp_enabled": read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "thp_defrag": read("/sys/kernel/mm/transparent_hugepage/defrag"),
        "overcommit_memory": read("/proc/sys/vm/overcommit_memory"),
        "swappiness": read("/proc/sys/vm/swappiness"),
        "cgroup_controllers": read(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/cgroup.controllers"),
    }
