# vattn-lab: 실험 노트북

상위 [README](../README.md) §4 검증 계획을 실행하는 Jupyter 노트북입니다. 수정 전 llama.cpp(`baseline`)와 요구 페이징 KV 버퍼를 구현한 포크(`vattn`)를 같은 조건에서 비교합니다.

> **Linux(VM 포함)에서 실행하세요.** 측정은 `/proc/<pid>/status`, `/proc/<pid>/smaps`, cgroup v2(`systemd-run --user`)를 사용합니다.

## 시작

```bash
sudo apt install -y build-essential cmake git unzip pipx python3-venv   # Ubuntu 기준
pipx install poetry
cd notebooks
poetry install
poetry run jupyter lab
```

`00_setup.ipynb`부터 순서대로 실행하세요.

## 노트북

| 노트북 | README §4 항목 | 결과 파일 (`results/`) |
|---|---|---|
| `00_setup` | 환경 기록, baseline worktree, 두 빌드, 모델·데이터 다운로드 | - |
| `01_demand_paging_demo` | 요구 페이징 동작 확인 (C 데모, llama.cpp 없이) | `01_demand_paging_demo.csv` |
| `02_memory_footprint` | RAM 사용량, 페이지 배정, 설정 독립성 (`-c` 변화) | `02_footprint.csv` |
| `03_token_growth` | 토큰 수 비례성, Flash Attention on/off에 따른 V 배치 영향 | `03_token_growth.csv` |
| `04_context_limit_cgroup` | **같은 RAM 한도에서 최대 컨텍스트 (핵심 지표)** | `04_ctx_ladder.csv`, `04_max_ctx.csv` |
| `05_correctness_speed` | 출력 동일성, perplexity, llama-bench, page fault 비용, 단위 테스트 | `05_*.csv` |
| `06_server_concurrency` | llama-server 동시 대화 (`-np`) | `06_server.csv` |

각 결과 CSV 옆의 `*.meta.json`에 모델, 스레드 수, 파라미터를 함께 저장합니다.

## 구성

```
notebooks/
├── pyproject.toml          # Poetry 프로젝트 (vattn_lab 패키지 포함)
├── vattn_lab/
│   ├── config.py           # 경로, 비교 대상(VARIANTS), 모델, 반복 횟수
│   ├── procmem.py          # /proc 측정 (VmSize, VmRSS, RssAnon, page fault, smaps KV 매핑) + 샘플러
│   ├── runner.py           # llama.cpp 도구 실행 + 측정, cgroup 제한, llama-server
│   ├── build.py            # baseline worktree, CMake 빌드, 모델·wikitext 다운로드
│   └── analysis.py         # 반복 실행(sweep), 중앙값 표, 저장, 그래프
├── c/demand_paging_demo.c  # 01번 노트북용 C 데모
└── results/                # 실험 결과 (CSV + meta.json)
```

## 설정

`vattn_lab/config.py` 또는 환경 변수로 바꿉니다.

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `VATTN_LLAMA_DIR` | `../llama.cpp` | 구현 중인 포크 (`vattn`) |
| `VATTN_BASELINE_REF` | `3b4d6ab3f` | 비교 기준 커밋 (`baseline`) |
| `VATTN_BASELINE_SRC` | `notebooks/.llama-baseline` | baseline worktree 위치 |
| `VATTN_MODEL` | `models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 실험 모델 |
| `VATTN_THREADS` | CPU 코어 수 | `-t` |

- **새 버퍼를 켜는 방법:** 요구 페이징 버퍼를 환경 변수나 CLI 옵션으로 켜도록 구현했다면 `config.VARIANTS["vattn"]`의 `env`/`args`를 채우세요. 별도 빌드로만 구분한다면 그대로 두면 됩니다.
- **기본 모델:** Llama-3.2-1B(토큰당 KV 32KiB, `-c 32768`에서 KV 1GiB)는 VM에서 빠르게 돌리기 위한 선택입니다. 팀 가이드 수치(Llama-3-8B, 토큰당 128KiB)를 재현하려면 `config.LLAMA3_8B`를 쓰세요.

## 측정 방법

| 지표 | 출처 | 비고 |
|---|---|---|
| `VmSize` | `/proc/<pid>/status` | 가상 주소 예약량 |
| `VmRSS`, `RssAnon`, `RssFile` | `/proc/<pid>/status` | KV 캐시는 익명 메모리라 **`RssAnon`이 주 지표**. mmap한 모델 가중치는 `RssFile` |
| `kv_est` (KV 추정 RSS) | `RssAnon` - (`-c 256` 실행의 `RssAnon`) | KV, REPACK 가중치, compute 버퍼가 인접 익명 매핑으로 합쳐져 smaps로 KV만 분리할 수 없어서, 같은 빌드의 바닥값을 빼서 추정 |
| `kv_map_rss` | `/proc/<pid>/smaps` | KV 버퍼 크기와 맞는 매핑을 찾았을 때만 기록 (매핑이 합쳐지면 빈 값) |
| `compute_mib`, `model_anon_mib` | llama.cpp 로그 | compute 버퍼, 익명 메모리에 올라간 가중치(예: ARM의 `CPU_REPACK`) |
| `minflt`, `majflt` | `/proc/<pid>/stat` | 누적 page fault |
| 단계 시각 | llama.cpp 로그 | `kv_alloc`(KV 버퍼 할당), `generate`(생성 시작), `perf`(종료 직전) |

모든 llama-completion 실행은 `--temp 0 --seed 42 --ignore-eos -ngl 0 --fit off -lv 4`로 고정합니다. `-lv 4`는 KV 버퍼 할당 로그(INFO 수준)를 받기 위해 필요합니다. `--fit off`는 남은 메모리에 맞춰 컨텍스트를 자동으로 줄이는 기능을 꺼서 `-c`가 그대로 적용되게 합니다.
