# 실험 보고서: llama.cpp CPU KV 캐시 요구 페이징 (구현 전후 비교)

vAttention(ASPLOS'25) 아이디어를 llama.cpp/ggml CPU 경로에 적용 | 측정일 2026-12-12 ~ 12-13 | 관련 문서: [README](README.md), [노트북](notebooks/README.md)

> **두 가지 구현 버전.** §2~§10은 환경변수(`LLAMA_KV_VMEM=1`)로 켜는 **실험용 버전**(3개 파일, +93줄)으로 측정한 결과입니다. 이후 같은 버퍼 코드를 정식 옵션(`--kv-lazy-alloc`)과 테스트를 갖춘 **업스트림 제안 버전**(31개 파일, +207/-16줄)으로 다시 구현했습니다. 이 버전도 핵심 실험을 다시 돌려 같은 결과를 확인했습니다(§11).

---

## 0. 한눈에 보기

| 질문 | 구현 전 (baseline) | 구현 후 (vattn) | 판정 |
|---|---|---|---|
| `-c 32768`, 32토큰 생성 시 KV가 차지하는 RAM | **1,006MiB** | **7MiB** | 99.3% 감소 |
| 4096토큰 생성 시 KV RAM (`-fa on`) | 1,006MiB | 135MiB (이론값 128MiB) | 쓴 만큼만 사용 |
| 서버 슬롯 8개, 요청 전 대기 상태 RssAnon | 2,894MiB | 848MiB | 2,046MiB 감소 |
| RAM 3.8GiB VM에서 띄울 수 있는 서버 슬롯 (슬롯당 8K) | 8개 (16개부터 시작 실패) | **32개 이상** (KV 8GiB 예약) | 4배 이상 |
| RAM 한도 1538MiB에서 시작 가능한 최대 `-c` | 15,360 | **131,072** (측정 상한) | 8.5배 이상 |
| 같은 한도에서 **실제로 처리한** 최대 토큰 수 | 11,126 (`-c 12288`) | 11,126 성공, 약 14.5K에서 OOM | **차이 없음** |
| 출력 결과 | - | 6/6 바이트 단위 동일, PPL 14.8702 동일 | 정확성 유지 |
| 속도 | - | `-fa on`: 차이 1% 안팎 / `-fa off`: 2~5% 느림 (§11.7 보충 재측정) | `-fa on` 저하 없음 |
| 코드 변경량 | - | 실험용 3개 파일 +93줄 / 업스트림 제안 버전 31개 파일 +207/-16줄 (§11) | |

**결론.**
1. **최대 컨텍스트(`-c`)와 RAM 점유가 분리됩니다.** KV 캐시는 설정한 최대 크기가 아니라 실제로 쓴 토큰 수만큼만 RAM을 차지합니다.
2. **효과가 큰 경우:** 대화가 짧거나, 여러 슬롯이 대부분 놀고 있는 서버입니다.
3. **효과가 없는 경우:** 모든 토큰을 실제로 쓰는 긴 대화입니다. 최대 사용량(peak)은 줄지 않습니다. 이 기법은 메모리를 압축하는 것이 아니라 미리 잡아 두는 낭비를 없애는 것입니다.

---

## 1. 배경과 목표

llama.cpp는 컨텍스트를 만들 때 `-c` 크기에 맞춰 KV 캐시 버퍼를 할당합니다. 그다음 `ggml_backend_buffer_clear(buf, 0)`로 버퍼 전체를 0으로 채웁니다. `memset`이 모든 페이지에 쓰기를 하므로, 운영체제는 아직 쓰지도 않은 KV 공간 전체에 물리 메모리를 즉시 할당합니다.

vAttention의 핵심은 가상 주소는 연속으로 크게 예약하고, 물리 메모리는 실제로 쓸 때 할당하는 것입니다(요구 페이징). 이번 실험의 질문은 세 가지입니다.

1. 기존 llama.cpp가 정말 KV 전체를 RAM에 올리는가? (문제 입증)
2. 요구 페이징 버퍼로 바꾸면 RAM 점유가 실제 사용량을 따라가는가? (효과)
3. 그 대가로 정확성이나 속도를 잃는가? (비용)

## 2. 구현

### 2.1 설계

| 단계 | 기존 CPU 버퍼 (`CPU`) | 새 버퍼 (`CPU_VMEM`) |
|---|---|---|
| 할당 | `ggml_aligned_malloc` (posix_memalign) | `mmap(PROT_READ\|PROT_WRITE, MAP_PRIVATE\|MAP_ANONYMOUS\|MAP_NORESERVE)` |
| `clear(0)` | `memset(0)`: 전체 페이지에 물리 메모리 할당 | `madvise(MADV_DONTNEED)`: 물리 메모리를 반환하고, 다시 읽으면 0 |
| `clear(값≠0)` | `memset` | `memset` (기존과 같음) |
| 해제 | `free` | `munmap` |
| 텐서 읽기·쓰기·복사 | `memcpy` | 기존 함수 재사용 |
| 다른 OS | - | Linux가 아니면 기존 `CPU` 버퍼 타입 반환 |

**설계 근거**
- **`MADV_DONTNEED`를 쓴 이유:** Linux에서 private anonymous 매핑에 이 플래그를 쓰면 다음 접근 때 0으로 채워진 페이지가 보장됩니다. 그래서 기존 `clear(0)`의 의미("버퍼를 0으로")가 그대로 유지됩니다. macOS의 `MADV_DONTNEED`나 `MADV_FREE`는 이것을 보장하지 않아서 Linux로 한정했습니다.
- **`MAP_NORESERVE`를 쓴 이유:** 기본 overcommit 정책(`overcommit_memory=0`)은 RAM과 스왑을 합친 것보다 큰 단일 할당을 거부합니다(구현 전 측정에서 `-c 131072`가 `malloc` 단계에서 실패, §4.4). 스왑 예약을 하지 않으면 이 검사를 받지 않습니다.
- **`madvise`가 실패하면:** `memset`으로 되돌아갑니다. 의미가 유지되는 안전한 대체 경로입니다.
- **정렬:** `mmap` 결과는 페이지(4KiB) 단위로 정렬되므로 `TENSOR_ALIGNMENT`(32B)를 자동으로 만족합니다.
- **크기 0 버퍼:** 상위 함수 `ggml_backend_buft_alloc_buffer`가 미리 처리하므로 따로 분기가 필요 없습니다.
- **스케줄러 호환:** `is_host = true`라서 CPU 백엔드의 `supports_buft`(`ggml_backend_buft_is_host`)를 통과합니다. 스케줄러는 이 버퍼를 기존 CPU 버퍼와 똑같이 다룹니다.

### 2.2 KV 캐시 연결 (실험용 스위치)

`src/llama-kv-cache.cpp`에서 레이어별 버퍼 타입을 고른 **뒤**, 그 결과가 `ggml_backend_cpu_buffer_type()`이고 환경변수 `LLAMA_KV_VMEM=1`이 설정되어 있으면 `CPU_VMEM`으로 바꿉니다.

**주의:** 처음에는 기본 버퍼 타입만 바꿨는데, `-ngl 0`이어도 `offload_kqv`가 기본값 true입니다. 그래서 `model.dev_layer(il)`(CPU 장치)의 버퍼 타입으로 다시 덮어써집니다. 이 때문에 "선택이 끝난 뒤 교체"하는 방식으로 고쳤습니다. GPU에 올라간 레이어의 KV에는 영향이 없습니다.

같은 파일의 `LLAMA_ATTN_ROT_DISABLE`처럼 환경변수로 켜고 끄는 방식은 실험용입니다. 업스트림에 제안할 때는 `llama_context_params`의 플래그나 CLI 옵션으로 바꿔야 합니다(§7).

### 2.3 코드 변경 상세

기준 커밋 `3b4d6ab3f` 대비 `git diff --numstat` 결과입니다. **3개 파일, 93줄 추가, 0줄 삭제**입니다. 기존 코드는 한 줄도 고치거나 지우지 않았고, 새 코드를 덧붙이기만 했습니다.

**파일별 요약**

| 파일 | 계층 | 추가 | 실제 코드 | 주석 | 전처리기 | 빈 줄 |
|---|---|---:|---:|---:|---:|---:|
| [ggml/include/ggml-backend.h](llama.cpp/ggml/include/ggml-backend.h) | ggml 공개 API | 4 | 1 | 2 | 0 | 1 |
| [ggml/src/ggml-backend.cpp](llama.cpp/ggml/src/ggml-backend.cpp) | ggml 버퍼 구현 | 81 | 58 | 2 | 6 | 15 |
| [src/llama-kv-cache.cpp](llama.cpp/src/llama-kv-cache.cpp) | llama KV 캐시 | 8 | 5 | 1 | 0 | 2 |
| **합계** | | **93** | **64** | **5** | **6** | **18** |

**위치와 역할별 상세** (줄 번호는 수정 후 파일 기준)

| 파일:줄 | 추가된 요소 | 줄 수 | 내용 |
|---|---|---:|---|
| [ggml-backend.h:476-479](llama.cpp/ggml/include/ggml-backend.h#L476-L479) | `ggml_backend_cpu_vmem_buffer_type()` 선언 | 4 | 공개 API 함수 1개 추가 |
| [ggml-backend.cpp:31-34](llama.cpp/ggml/src/ggml-backend.cpp#L31-L34) | `#include <sys/mman.h>` | 4 | Linux에서만 포함 |
| [ggml-backend.cpp:2996-2999](llama.cpp/ggml/src/ggml-backend.cpp#L2996-L2999) | `free_buffer` | 4 | `free` 대신 `munmap` |
| [ggml-backend.cpp:3001-3007](llama.cpp/ggml/src/ggml-backend.cpp#L3001-L3007) | `clear` | 7 | **핵심.** 0으로 채울 때 `memset` 대신 `madvise(MADV_DONTNEED)`, 실패하면 `memset` |
| [ggml-backend.cpp:3009-3024](llama.cpp/ggml/src/ggml-backend.cpp#L3009-L3024) | 버퍼 함수 테이블 | 16 | 기존 CPU 버퍼 함수 5개(`get_base`, `memset_tensor`, `set/get_tensor`, `cpy_tensor`)를 그대로 재사용하고 `free`, `clear`만 교체 |
| [ggml-backend.cpp:3026-3030](llama.cpp/ggml/src/ggml-backend.cpp#L3026-L3030) | `get_name` | 5 | 이름 `"CPU_VMEM"` (로그에서 확인용) |
| [ggml-backend.cpp:3032-3040](llama.cpp/ggml/src/ggml-backend.cpp#L3032-L3040) | `alloc_buffer` | 9 | **핵심.** `malloc` 대신 `mmap(MAP_NORESERVE)`로 예약만 |
| [ggml-backend.cpp:3042-3059](llama.cpp/ggml/src/ggml-backend.cpp#L3042-L3059) | 버퍼 타입 객체 | 18 | 기존 CPU 버퍼 타입과 같은 구조. 정렬·`is_host`는 기존 함수 재사용 |
| [ggml-backend.cpp:3061-3067](llama.cpp/ggml/src/ggml-backend.cpp#L3061-L3067) | Linux 외 대체 경로 | 7 | macOS·Windows에서는 기존 CPU 버퍼 타입 반환 (동작 변화 없음) |
| [llama-kv-cache.cpp:165-168](llama.cpp/src/llama-kv-cache.cpp#L165-L168) | `LLAMA_KV_VMEM` 읽기 | 4 | 실험용 스위치. 같은 파일의 `LLAMA_ATTN_ROT_DISABLE`과 같은 방식 |
| [llama-kv-cache.cpp:227-230](llama.cpp/src/llama-kv-cache.cpp#L227-L230) | 버퍼 타입 교체 | 4 | 스위치가 켜져 있고 레이어 KV가 CPU에 있을 때만 `CPU_VMEM` 사용 |

**성격별로 다시 묶으면**

| 성격 | 줄 수 | 설명 |
|---|---:|---|
| 새 동작 (핵심 로직) | 약 10 | `mmap` 예약과 실패 처리, `madvise` 해제와 `memset` 대체 경로, `munmap` |
| ggml 버퍼 타입 형식 맞추기 | 약 50 | 함수 테이블, 타입 객체, 이름 함수, 함수 선언부. 기존 CPU 버퍼와 같은 패턴을 따름 |
| 플랫폼 분기 | 약 13 | `#ifdef __linux__`, include, Linux 외 대체 경로 |
| llama 연결 | 8 | 환경변수 확인과 버퍼 타입 교체 |
| 공개 API | 4 | 헤더 선언 |

**영향 범위**
- 스위치(`LLAMA_KV_VMEM`)를 켜지 않으면 기존 동작과 완전히 같습니다. 새 함수가 호출되지 않습니다.
- 바뀌는 것은 CPU에 있는 KV 캐시 버퍼뿐입니다. 모델 가중치, compute 버퍼, GPU에 올라간 KV는 건드리지 않습니다.
- KV 캐시 읽기·쓰기 코드(attention 연산, 셀 관리)는 바꾸지 않았습니다. 버퍼가 일반 호스트 메모리처럼 보이기 때문입니다.

전체 diff는 [부록 A](#부록-a-구현-diff) 및 [notebooks/patches/vattn-kv-vmem.diff](notebooks/patches/vattn-kv-vmem.diff)에 있습니다. 커밋은 하지 않았습니다.

## 3. 실험 방법

### 3.1 환경

| 항목 | 값 |
|---|---|
| 호스트 / VM | macOS, Lima `vz` VM |
| VM | Ubuntu 26.04.1 LTS, 커널 7.0.0-44, aarch64, vCPU 4, RAM 3.8GiB, 스왑 없음 |
| 커널 설정 | THP `madvise`, `overcommit_memory=0`, cgroup v2 |
| 빌드 | GCC 15.2.0, CMake 4.2.3, `Release`, `GGML_NATIVE=ON` |
| baseline | llama.cpp `3b4d6ab3f` 원본 (git worktree `notebooks/.llama-baseline`) |
| vattn | 같은 커밋 + §2 패치, 실행 시 `LLAMA_KV_VMEM=1` |
| 모델 | Llama-3.2-1B-Instruct Q4_K_M (770MiB), 16 layers, KV f16, **토큰당 KV 32KiB** |
| 고정 옵션 | `-t 4 -ngl 0 --fit off --temp 0 --seed 42 --ignore-eos --no-warmup -lv 4` |

### 3.2 측정 지표

| 지표 | 출처 | 의미 |
|---|---|---|
| `RssAnon` | `/proc/<pid>/status` (50ms 간격 샘플링) | 실제 RAM을 차지하는 익명 메모리. KV는 여기에 포함됩니다 |
| `VmSize` | 같은 곳 | 예약된 가상 주소 공간 |
| `kv_est` | `RssAnon − (같은 빌드로 -c 256 실행했을 때의 RssAnon)` | KV가 차지한 RAM 추정치 (§3.3) |
| `kv_est_after_alloc` | KV 할당 로그가 나온 시점의 `kv_est` | 대화 시작 전 점유량 |
| `minflt` | `/proc/<pid>/stat` | minor page fault 수 |
| `eval_tps` | llama.cpp 성능 로그 | 생성 속도 |
| 메모리 한도 | `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0` | cgroup v2로 RAM 상한 지정 |

### 3.3 `kv_est`를 쓰는 이유

이 환경(ARM)에서는 KV 버퍼, 재배치된 가중치(`CPU_REPACK` 762MiB), compute 버퍼가 인접한 익명 매핑이라 커널이 하나의 VMA로 합칩니다. 그래서 `/proc/<pid>/smaps`로 KV 매핑만 따로 볼 수 없습니다. 대신 가장 작은 컨텍스트(`-c 256`) 실행을 바닥값으로 두고 차이를 KV 점유로 봤습니다. 바닥값은 baseline 843MiB, vattn 836MiB입니다.

### 3.4 실험 목록

| # | 노트북/스크립트 | 내용 | 반복 |
|---|---|---|---|
| 01 | `01_demand_paging_demo` + C 프로그램 | llama.cpp 없이 1GiB 버퍼로 `memset` vs `madvise` 동작 확인 | 1 |
| 02 | `02_memory_footprint` | `-c` 2K~32K, 32토큰 생성 시 RAM 점유 | 5 |
| 03 | `03_token_growth` | `-c 32768` 고정, 생성 128~4096토큰, `-fa on/off` | 3 |
| 04 | `04_context_limit_cgroup` | 1538MiB 한도에서 `-c` 4K~131K 성공 여부, 최대 `-c` 이분 탐색 | 3 |
| 05 | `05_correctness_speed` + `scripts/rebench.py` | 출력 동일성, perplexity, llama-bench | 1~3 |
| 06 | `06_server_concurrency` | llama-server 슬롯 1~8개, 동시 요청 | 3 |
| S1 | `scripts/supplementary.py A` | 1538MiB 한도에서 **실제로 처리 가능한 토큰 수** (긴 프롬프트) | 1 |
| S2 | `scripts/supplementary.py B` | 서버 슬롯 16·32개 | 1 |

S1과 S2는 노트북만으로는 답할 수 없는 질문("정말 쓸 수 있는 양은?", "슬롯을 더 늘릴 수 있나?")을 확인하려고 구현 후 추가했습니다.

### 3.5 진행 순서

1. **기준선 측정 (12-12):** `vattn`이 baseline과 같은 코드인 상태로 01~06을 실행했습니다. 측정 도구가 같은 코드끼리 같은 값을 내는지 확인하는 단계입니다. 결과는 `notebooks/results_pre_impl/`, `notebooks/runs_pre_impl/`에 보관했습니다.
2. **구현 (12-13):** §2 패치를 작성했습니다. 이어서 VM에서 vattn 빌드만 다시 빌드하고, 직접 실행해서 확인했습니다(`-c 32768`에서 최대 RSS 2686MB → 1657MB, 출력 md5 동일).
3. **재측정:** 02~06을 순서대로 실행했습니다. 실행 중에는 VM에서 다른 작업을 하지 않았습니다.
4. **벤치마크 재측정:** 05번의 llama-bench 표준편차가 커서, 두 빌드를 번갈아 3라운드 다시 측정했습니다.
5. **보충 실험:** S1, S2를 실행했습니다.

## 4. 결과

### 4.1 요구 페이징 동작 확인 (01, C 데모)

| 단계 | RssAnon | page fault | 시간 |
|---|---:|---:|---:|
| `mmap` 예약 직후 | 2MiB | 7 | 0.003ms |
| baseline 방식: `memset(0)` 전체 | **1,026MiB** | 262,144 | 171ms |
| vattn 방식: 128MiB씩 쓰기 | 130 → 1,026MiB | 단계마다 32,768 | 단계마다 18~59ms |
| vattn 방식: `madvise(MADV_DONTNEED)` | **2MiB** | 0 | 26ms |
| 해제 후 전체 읽기 | 2MiB (0으로 읽힘 확인) | 262,144 | - |

`madvise` 뒤에는 RAM이 즉시 반환되고 내용은 0으로 읽힙니다. `clear(0)`을 이것으로 대체해도 의미가 같다는 근거입니다.

### 4.2 최대 컨텍스트와 RAM 점유 (02)

32토큰 생성, 5회 중앙값입니다.

| `-c` | KV 버퍼 | baseline 할당 직후 `kv_est` | **vattn 할당 직후 `kv_est`** | baseline 최대 RssAnon | **vattn 최대 RssAnon** | VmSize (둘 다) |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 64MiB | 61MiB | **4.7MiB** | 904MiB | **841MiB** | 2,060MiB |
| 4,096 | 128MiB | 125MiB | **4.1MiB** | 967MiB | **840MiB** | 2,126MiB |
| 8,192 | 256MiB | 253MiB | **4.8MiB** | 1,097MiB | **843MiB** | 2,262MiB |
| 16,384 | 512MiB | 510MiB | **5.7MiB** | 1,353MiB | **842MiB** | 2,525MiB |
| 32,768 | 1,024MiB | 1,006MiB | **6.7MiB** | 1,849MiB | **844MiB** | 3,051MiB |

- **baseline:** `-c`를 2배로 늘리면 RssAnon도 KV 증가분만큼 그대로 늘어납니다(16K → 32K에서 +496MiB).
- **vattn:** `-c`가 16배 커져도 RssAnon은 840~844MiB로 거의 일정합니다. 가상 주소 예약(VmSize)은 두 빌드가 같습니다. 즉 **예약은 그대로이고 실제 점유만 사라진 것**입니다.
- vattn의 남은 4~7MiB는 프롬프트 13토큰(0.4MiB)과 페이지 단위 올림(레이어 16개 × K/V 텐서 2개, 텐서마다 최소 1페이지), 그리고 측정 잡음입니다.

### 4.3 생성 토큰 수에 따른 KV 점유 (03)

`-c 32768` 고정, 3회 중앙값입니다. 이론값은 (프롬프트 12 + 생성 n) × 32KiB입니다.

**`-fa on`** (Flash Attention 사용, V 캐시를 토큰 순서대로 저장)

| 생성 토큰 | 이론값 | baseline `kv_est` | **vattn `kv_est`** | baseline tok/s | vattn tok/s | baseline minflt | vattn minflt |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4.4MiB | 1,006MiB | **11.0MiB** | 72.7 | 78.4 | 37,880 | 11,481 |
| 512 | 16.4MiB | 1,006MiB | **23.2MiB** | 87.2 | 88.0 | 34,783 | 14,280 |
| 1,024 | 32.4MiB | 1,006MiB | **38.6MiB** | 80.6 | 77.6 | 34,257 | 17,878 |
| 2,048 | 64.4MiB | 1,005MiB | **71.0MiB** | 67.5 | 73.4 | 35,273 | 26,735 |
| 4,096 | 128.4MiB | 1,006MiB | **134.9MiB** | 47.5 | 52.7 | 34,297 | 42,537 |

**`-fa off`** (V 캐시를 전치해서 저장)

| 생성 토큰 | 이론값 | baseline `kv_est` | **vattn `kv_est`** | baseline tok/s | vattn tok/s | baseline minflt | vattn minflt |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4.4MiB | 1,003MiB | **43.9MiB** | 82.1 | 83.7 | 29,384 | 36,566 |
| 512 | 16.4MiB | 1,003MiB | **67.2MiB** | 76.6 | 67.8 | 28,875 | 39,906 |
| 1,024 | 32.4MiB | 1,003MiB | **75.1MiB** | 68.4 | 62.5 | 27,854 | 43,785 |
| 2,048 | 64.4MiB | 1,003MiB | **124.3MiB** | 61.9 | 62.9 | 26,229 | 59,529 |
| 4,096 | 128.4MiB | 1,004MiB | **187.8MiB** | 52.6 | 51.4 | 25,989 | 82,128 |

**해석**
- **`-fa on`:** vattn의 KV 점유가 이론값을 거의 정확히 따라갑니다. 차이는 6~7MiB로, 대부분 텐서마다 페이지 단위로 올려 잡히는 몫입니다.
- **`-fa off`:** 이론값보다 약 40~60MiB 많습니다.
  - 원인은 전치 저장된 V 캐시입니다. V의 차원 하나(512개 × 16레이어 = 8,192행)마다 `-c` 길이의 행이 있고, 토큰 하나가 모든 행에 2바이트씩 씁니다.
  - 그래서 첫 토큰부터 8,192행 × 4KiB = 32MiB가 한꺼번에 올라가고, 2,048토큰(4KiB / 2B)마다 다시 32MiB씩 늘어납니다.
  - 그래도 baseline(1,003MiB)보다 훨씬 작습니다. 다만 **`-fa on`일 때 효과가 가장 깔끔합니다.**
- **page fault:** baseline은 생성 길이와 상관없이 일정합니다(시작할 때 한 번에 발생). vattn은 쓴 만큼 늘어납니다. vattn이 baseline보다 적은 구간도 있는데, baseline은 시작할 때 `memset`이 KV 전체에서 폴트를 내기 때문입니다.
- **생성 속도:** 같은 행의 차이가 양방향으로 ±10% 안에 흩어져 있어 측정 잡음으로 판단합니다(§4.6).

### 4.4 같은 RAM 한도에서의 최대 컨텍스트 설정 (04)

cgroup `MemoryMax = 모델 + 768MiB = 1538MiB`(스왑 0), `-lm none`(가중치를 익명 메모리로 로드), 64토큰 생성, 3회 반복입니다.

| `-c` | 4,096 | 8,192 | 15,360 | 16,384 | 32,768 | 65,536 | 131,072 |
|---|---|---|---|---|---|---|---|
| baseline | 성공 3/3 | 성공 3/3 | 성공 (최대) | OOM kill | OOM kill | OOM kill | `malloc` 실패 |
| **vattn** | 성공 3/3 | 성공 3/3 | 성공 | **성공 3/3** | **성공 3/3** | **성공 3/3** | **성공 3/3** |

| `-c` | baseline 최대 RssAnon | vattn 최대 RssAnon | vattn VmSize |
|---:|---:|---:|---:|
| 4,096 | 1,173MiB | 1,047MiB | 1,568MiB |
| 8,192 | 1,303MiB | 1,050MiB | 1,705MiB |
| 16,384 | (1,521MiB에서 kill) | 1,050MiB | 1,969MiB |
| 32,768 | (kill) | 1,050MiB | 2,493MiB |
| 131,072 | (할당 실패) | 1,057MiB | **5,667MiB** |

- **최대 `-c`:** baseline은 **15,360**(이분 탐색, 1024 단위)이고, vattn은 측정 사다리 끝인 **131,072까지 모두 성공**했습니다(모델 학습 길이의 상한). 그래서 vattn의 실제 상한은 더 클 수 있습니다.
- **`-c 131072`:** vattn은 RAM(3.8GiB)보다 큰 5.5GiB 가상 주소를 예약하고도 RAM은 1,057MiB만 썼습니다. `MAP_NORESERVE`의 효과입니다.
- **baseline이 실패하는 시점:** 16K부터 `clear(0)`이 KV 전체를 쓰는 순간 OOM killer에 종료됩니다(약 0.4초, 토큰 생성 전).

### 4.5 실제로 처리할 수 있는 토큰 수 (S1, 보충 실험)

04번은 `-c` **설정**이 가능한지를 봤습니다. 이번에는 같은 1538MiB 한도에서 긴 프롬프트(wikitext)를 넣어 **실제로 몇 토큰까지 처리되는지** 측정했습니다. 조건은 `-fa on -lm none`, 8토큰 생성입니다.

| 빌드 | `-c` | 프롬프트 토큰 | 결과 | 최대 RssAnon |
|---|---:|---:|---|---:|
| vattn | 131,072 | 3,690 | 성공 | 1,231MiB |
| vattn | 131,072 | 7,318 | 성공 | 1,348MiB |
| vattn | 131,072 | 11,126 | 성공 | 1,469MiB |
| vattn | 131,072 | 약 14,500 | OOM kill (처리 도중, 160초) | 1,534MiB |
| baseline | 15,360 | 3,690 | OOM kill (시작 0.7초) | 1,533MiB |
| baseline | 8,192 | 3,690 | 성공 | 1,361MiB |
| baseline | 10,240 | 7,318 | 성공 | 1,430MiB |
| baseline | 12,288 | 11,126 | 성공 | 1,496MiB |
| baseline | 14,336 | 약 11,100 | OOM kill (시작 0.96초) | 1,525MiB |

- **최대 사용량은 줄지 않습니다.** 두 빌드 모두 약 11K토큰까지 성공했고, 1538MiB 한도에서 실제로 처리할 수 있는 양은 비슷합니다.
- **vattn의 RAM 증가율:** 3,690 → 11,126토큰에서 238MiB가 늘었습니다. 토큰당 32.8KiB로, KV 크기(32KiB)와 일치합니다.
- **차이는 "실패하는 방식"에 있습니다.**
  - **baseline:** `-c`를 메모리에 맞게 **미리** 정해야 합니다. 조금만 크게 잡으면(`-c 14336`) 프롬프트를 하나도 처리하지 못하고 시작 단계에서 죽습니다. 04번에서 성공한 15,360도 긴 프롬프트의 compute 메모리가 더해지자 실패했습니다.
  - **vattn:** `-c`를 크게 잡아 두면 메모리가 허락하는 만큼 처리하고, 정말 메모리가 바닥나는 시점에만 실패합니다.

### 4.6 정확성과 속도 (05)

| 항목 | 결과 |
|---|---|
| 생성 문장 비교 (프롬프트 3개 × `-c` 4096/32768, 128토큰, greedy) | **6/6 바이트 단위 동일** (길이 617/550/667자) |
| Perplexity (wikitext-2, `-c 512`, 40 chunks) | baseline **14.8702 ± 0.4187**, vattn **14.8702 ± 0.4187** |
| Perplexity 실행 시 최대 RssAnon | baseline 1,674MiB, vattn 1,675MiB (`-c 512`라 KV가 작아 차이 없음) |

**llama-bench** (`-p 512 -n 128 -d 0,4096 -r 5`, baseline/vattn 번갈아 3라운드, 단위 tok/s)

| 테스트 | baseline 라운드별 | vattn 라운드별 | 중앙값 비율 (vattn/baseline) |
|---|---|---|---:|
| pp512, depth 0 | 231.5 / 227.4 / 285.6 | 238.8 / 208.6 / 297.8 | 1.03 |
| tg128, depth 0 | 67.5 / 81.9 / 89.7 | 80.5 / 87.0 / 87.6 | 1.06 |
| pp512, depth 4096 | 104.0 / 109.4 / 129.5 | 116.4 / 122.4 / 118.0 | 1.08 |
| tg128, depth 4096 | 26.9 / 29.3 / 32.8 | 27.5 / 38.3 / 38.6 | 1.31 |

- **정확성:** 완전히 같습니다. `MADV_DONTNEED` 후 0으로 읽히는 동작이 `memset(0)`과 같다는 것이 실제 추론에서도 확인됐습니다.
- **속도:** 이번 측정은 같은 빌드 안에서도 라운드 간 편차가 최대 ±20%였습니다. 기준선 측정 때는 ±2%였으니, 호스트(macOS) 부하로 VM 성능이 흔들린 것으로 보입니다.
  - 이 잡음 안에서 **vattn이 느려진 항목은 없습니다.**
  - 다만 vattn이 빨라 보이는 것(특히 1.31)을 효과로 해석하면 안 됩니다. llama-bench는 `-c`를 필요한 만큼만 잡기 때문에 KV 낭비가 애초에 거의 없습니다.
  - 이론상 추가 비용은 토큰당 페이지 폴트 8회(32KiB / 4KiB)에 약 5µs이고, 토큰 생성 시간(10~30ms)의 0.05% 미만입니다.
- 노트북 05번이 처음 측정한 벤치마크 값은 표준편차가 커서 버리고, `results/05_bench.csv`를 위 재측정 값으로 덮어썼습니다.

### 4.7 llama-server 동시 대화 (06, S2)

슬롯당 컨텍스트 8,192, 슬롯 수만큼 64토큰 요청을 동시에 보냈습니다. 06은 3회 중앙값, S2는 1회입니다.

| 슬롯 | KV 버퍼 | baseline 대기 RssAnon | **vattn 대기 RssAnon** | baseline 요청 후 | **vattn 요청 후** | 처리 토큰 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256MiB | 1,097MiB | **850MiB** | 1,103MiB | **860MiB** | 76 |
| 2 | 512MiB | 1,354MiB | **851MiB** | 1,365MiB | **867MiB** | 152 |
| 4 | 1,024MiB | 1,867MiB | **843MiB** | 1,891MiB | **877MiB** | 304 |
| 8 | 2,048MiB | 2,894MiB | **848MiB** | 2,918MiB | **906MiB** | 608 |
| 16 (S2) | 4,096MiB | **시작 실패** | **857MiB** | - | **974MiB** | 1,216 |
| 32 (S2) | 8,192MiB | **시작 실패** | **874MiB** | - | **1,099MiB** | 2,432 |

- **baseline:** 대기 상태에서도 슬롯 수만큼 KV를 RAM에 올립니다. RAM 3.8GiB VM에서는 슬롯 8개가 한계였고, 16개부터는 시작하지 못했습니다.
- **vattn:** 대기 상태 RssAnon이 슬롯 수와 상관없이 **843~874MiB**입니다.
  - 32슬롯(KV 8GiB 예약, VmSize 10.2GiB)도 RAM 3.8GiB VM에서 정상적으로 요청을 처리했습니다.
  - 요청 후 증가분(32슬롯에서 225MiB)은 실제 토큰 2,432개분(76MiB)보다 큽니다. 슬롯마다 텐서별로 페이지가 올림되는 몫과 compute 메모리 때문입니다.

## 5. 분석

### 5.1 효과가 큰 경우와 없는 경우

| 사용 형태 | 효과 | 근거 |
|---|---|---|
| 큰 `-c`로 짧은 대화 | 매우 큼 (KV RAM 99% 감소) | §4.2, §4.3 |
| 서버의 여러 슬롯, 대부분 대기 | 매우 큼 (슬롯 수만큼 늘던 점유가 사라짐) | §4.7 |
| 메모리 한도가 정해진 컨테이너 | 큼 (`-c`를 미리 맞출 필요 없음, 시작 실패 없음) | §4.4, §4.5 |
| 모든 토큰을 다 쓰는 긴 대화 | 없음 (최대 사용량은 같음) | §4.5 |
| GPU에 올라간 KV | 해당 없음 (이번 범위 밖) | §2.2 |

### 5.2 `--fit`과의 관계

llama.cpp에는 `--fit`(기본 켜짐)이 있어서, `-c`를 지정하지 않으면 남은 메모리에 맞게 컨텍스트를 줄여 줍니다(최소 4096). 두 방식은 다음처럼 다릅니다.

- **`--fit`:** 최대 길이 자체를 줄입니다. 짧은 대화든 긴 대화든 그 길이를 넘지 못합니다.
- **요구 페이징:** 최대 길이를 유지하고 쓴 만큼만 RAM을 씁니다. 서버처럼 "슬롯마다 최대 길이는 필요하지만 대부분 짧게 쓰는" 경우에 `--fit`으로는 해결되지 않는 부분을 해결합니다.

### 5.3 구현 전에 예상했던 것과 실제 결과

| 예상 (기준선 보고서) | 실제 |
|---|---|
| 할당 직후 KV 점유 1006MiB → 수 MiB | 7MiB. 예상대로 |
| `-c 131072` 할당은 `MAP_NORESERVE`로 해결 | 해결됨. RAM보다 큰 5.5GiB 예약 성공 |
| THP 때문에 2MiB 단위로 늘 수 있음 | 이 VM에서는 관찰되지 않음(`-fa on`에서 이론값과 6~7MiB 차이). `MAP_PRIVATE\|MAP_ANONYMOUS` 매핑에 `MADV_HUGEPAGE`를 주지 않았고 THP가 `madvise` 모드이기 때문으로 보임. THP `always` 설정에서는 다시 확인이 필요함 |
| `-fa off`에서 전치 V 때문에 비례 증가가 깨질 수 있음 | 확인됨. 첫 토큰에 약 32MiB, 2,048토큰마다 32MiB씩 계단식 증가 |
| 구현 후 컨텍스트 상한은 compute 버퍼가 결정 | 부분적으로 확인됨. 실제 처리 한도는 KV + compute 실사용량으로 정해지고, 최대 처리량은 baseline과 비슷함(§4.5) |

## 6. 한계와 위협 요인

1. **측정 잡음:** 이번 벤치마크는 호스트 부하로 편차가 ±20%였습니다. "느려지지 않는다"는 말할 수 있지만, 5% 이하의 작은 차이는 판단할 수 없습니다. 속도를 주장하려면 전용 Linux 머신에서 다시 측정해야 합니다.
2. **모델 하나, 환경 하나:** 1B 모델과 aarch64 VM에서만 측정했습니다. 8B(토큰당 KV 128KiB)와 x86에서는 추가 측정이 필요합니다.
3. **메모리 반환은 `clear(true)`에서만:** 대화 중 일부 시퀀스를 지우는 `seq_rm`은 RAM을 돌려주지 않습니다. 서버에서 슬롯이 한 번 길게 쓰이면 그 RAM은 다음 `clear`까지 남습니다. vAttention의 "해제" 부분은 아직 구현하지 않았습니다.
4. **OOM의 시점이 바뀜:** baseline은 시작할 때 실패하지만, vattn은 처리 도중에 실패할 수 있습니다(§4.5에서 160초 후 kill). 서버 운영에서는 이것이 장점일 수도, 단점일 수도 있습니다. `overcommit_memory=2`에서는 `MAP_NORESERVE`가 무시됩니다.
5. **`kv_est`는 추정치:** 바닥값을 빼는 방식이라 compute 버퍼의 실사용 변화가 섞일 수 있습니다. 표준편차는 1MiB 이하였습니다.
6. **S1과 S2는 1회 측정:** 노트북 실험(3~5회)보다 반복이 적습니다.
7. **테스트:** `test-backend-ops`는 다시 빌드했지만 이 버퍼 타입을 직접 다루는 단위 테스트는 아직 없습니다.

## 7. 다음 단계

1. **업스트림 제안 전 정리:** 정식 옵션, 중복 작업 검색, 테스트 추가까지 완료했습니다(§11). 남은 일은 이슈로 먼저 관심도를 확인하는 것입니다(§11.8).
2. **해제 기능:** `seq_rm`이나 슬롯 종료 시 해당 셀 범위만 `madvise`하는 방법을 검토합니다. 셀이 연속하지 않아서 페이지 단위로 정렬하는 문제가 있습니다.
3. **추가 측정:** 전용 Linux 머신에서 속도를 재측정하고, 8B 모델, THP `always`, x86에서 측정합니다.
4. **`-fa off` 개선:** 전치 V의 계단식 증가를 문서화하거나, `-fa on`을 권장합니다.

## 8. 실험 과정에서 바꾼 측정 코드

| 파일 | 변경 | 이유 |
|---|---|---|
| [notebooks/vattn_lab/config.py](notebooks/vattn_lab/config.py) | 실험용 버전 측정 때 `VARIANTS["vattn"].env = {"LLAMA_KV_VMEM": "1"}`, 업스트림 버전 측정 때 `args = ("--kv-lazy-alloc",)` | 구현한 스위치로 vattn을 켬 |
| 같은 파일 | 결과 폴더를 `VATTN_RESULTS_DIR` 환경변수로 바꿀 수 있게 함 | 업스트림 버전 결과가 기존 결과를 덮어쓰지 않도록 |
| [notebooks/vattn_lab/runner.py](notebooks/vattn_lab/runner.py) | 모든 실행에 `-lv 4`, 타임스탬프를 허용하는 정규식, `common_perf_print` 인식 | 이 llama.cpp 버전은 기본 로그 수준에서 KV 크기를 출력하지 않음 |
| 같은 파일 | `kv_cpu_bytes`는 이름이 `CPU`로 시작하는 버퍼를 모두 합산 | `CPU_VMEM` 버퍼도 자동으로 집계됨 (수정 불필요 확인) |
| [notebooks/vattn_lab/analysis.py](notebooks/vattn_lab/analysis.py) | `add_kv_estimate` (바닥값 차감 `kv_est`) | 합쳐진 VMA 때문에 smaps로 KV를 분리할 수 없음 |
| [notebooks/vattn_lab/procmem.py](notebooks/vattn_lab/procmem.py) | 좀비 상태 샘플 제외, KV 매핑 매칭에 실패하면 0이 아닌 빈 값 | 잘못된 0 기록 방지 |
| [notebooks/pyproject.toml](notebooks/pyproject.toml) | Python `<3.15` | VM의 Python 3.14 지원 |
| [notebooks/scripts/rebench.py](notebooks/scripts/rebench.py) | 두 빌드를 번갈아 llama-bench 3라운드 | 노트북의 연속 측정이 부하 변화에 취약 |
| [notebooks/scripts/supplementary.py](notebooks/scripts/supplementary.py) | S1(실제 처리 토큰 수), S2(슬롯 16·32) | 노트북만으로는 답할 수 없는 질문 |

## 9. 산출물 위치

| 경로 | 내용 |
|---|---|
| [notebooks/results/](notebooks/results/) | 구현 후 원자료 CSV + meta.json (02~06, S1, S2). 01은 기준선 측정 때와 같음 |
| [notebooks/results_pre_impl/](notebooks/results_pre_impl/) | 구현 전(두 빌드 동일 코드) 원자료 |
| [notebooks/runs/](notebooks/runs/) | 구현 후 실행된 노트북 (그래프 포함) |
| [notebooks/runs_pre_impl/](notebooks/runs_pre_impl/) | 구현 전 실행된 노트북 |
| [notebooks/patches/vattn-kv-vmem.diff](notebooks/patches/vattn-kv-vmem.diff) | 실험용 버전 diff |
| [notebooks/patches/upstream-kv-lazy-alloc.diff](notebooks/patches/upstream-kv-lazy-alloc.diff) | 업스트림 제안 버전 diff (llama.cpp `kv-lazy-alloc` 브랜치의 미커밋 변경) |
| [notebooks/results_upstream/](notebooks/results_upstream/), [notebooks/runs_upstream/](notebooks/runs_upstream/) | 업스트림 제안 버전 검증 측정 (02, 04, 06, S2) |

## 10. 재현 방법

```bash
limactl start default && limactl shell default
sudo apt install -y build-essential cmake git unzip pipx python3-venv rsync && pipx install poetry
# 공유 폴더는 VM에서 읽기 전용이므로 VM 디스크로 복사 (.venv, 최상위 docs 제외)
rsync -a --exclude /docs --exclude .venv <호스트 경로>/vattention-contribute/ ~/vattention-contribute/
cd ~/vattention-contribute/notebooks && poetry install
poetry run jupyter nbconvert --to notebook --execute 00_setup.ipynb --output-dir runs   # 두 빌드 + 모델 + 데이터
for nb in 01_demand_paging_demo 02_memory_footprint 03_token_growth 04_context_limit_cgroup \
          05_correctness_speed 06_server_concurrency; do
  poetry run jupyter nbconvert --to notebook --execute $nb.ipynb --output-dir runs --ExecutePreprocessor.timeout=-1
done
poetry run python scripts/rebench.py
poetry run python scripts/supplementary.py A vattn
poetry run python scripts/supplementary.py A baseline
poetry run python scripts/supplementary.py B
```

패치를 직접 확인하는 방법 (현재 `config.py`는 업스트림 제안 버전 기준):

```bash
# 업스트림 제안 버전
llama.cpp/build/bin/llama-completion -m <model> -c 32768 -n 32 -p "Hello" -ngl 0 --fit off -lv 4 --kv-lazy-alloc
# 로그에 "kv_lazy_alloc = true", "CPU_Lazy KV buffer size = 1024.00 MiB"가 나오면 적용된 것
# 실험용 버전(§2)은 환경변수 LLAMA_KV_VMEM=1, 버퍼 이름 CPU_VMEM
```

소요 시간(4 vCPU): 빌드 약 8분, 02 1분, 03 33분, 04 1분, 05 6분, 06 1분, 벤치마크 재측정 9분, S1 약 10분, S2 1분.

## 11. 업스트림 제안 버전 구현

§2의 실험용 버전은 환경변수로만 켤 수 있고 테스트가 없어서, llama.cpp에 그대로 제안할 수 없습니다. 같은 버퍼 코드를 기반으로, llama.cpp의 기여 규칙([AGENTS.md](llama.cpp/AGENTS.md), [CONTRIBUTING.md](llama.cpp/CONTRIBUTING.md), [skills/code-review/SKILL.md](llama.cpp/skills/code-review/SKILL.md))에 맞춘 버전을 다시 구현했습니다.

**작업 상태:** llama.cpp 저장소의 로컬 브랜치 `kv-lazy-alloc`에 **커밋하지 않은 변경**으로만 있습니다. 푸시나 PR 생성은 하지 않았습니다.

### 11.1 설계 결정 (기여자 결정 사항)

| 결정 | 선택 | 고려한 다른 안 |
|---|---|---|
| 켜는 방법 | `llama_context_params.kv_lazy_alloc` + CLI `--kv-lazy-alloc`/`--no-kv-lazy-alloc` + 환경변수 `LLAMA_ARG_KV_LAZY_ALLOC`, **기본값 꺼짐** | 항상 켜기(API 변경 없음, 대신 기존 동작이 바뀜), 환경변수 유지(정식 기능으로 받아들여지기 어려움) |
| 첫 PR 범위 | 지연 할당 + `clear(0)` 반환만 | `seq_rm` 때 RAM 반환까지 포함(복잡도와 리뷰 부담이 큼, 후속 PR로 미룸) |
| 옵션 전달 방식 | KV 캐시 생성자마다 `bool lazy_alloc` 인자 추가 | `llama_memory_bufs`에서 처리(새 패턴), 모델 단위 설정(`llama_model_set_attn_rot` 방식, 컨텍스트별 설정 관례와 다름) |

**생성자마다 인자를 추가한 이유: 기존 코드와의 유사성**

이번 구현은 실제로 제출한 PR이 아닙니다. 다만 실제로 제안할 때 리뷰어가 익숙하게 읽을 수 있도록, **기존 코드와 최대한 비슷한 모양으로 구현하는 것**을 우선했습니다.

- **llama.cpp가 이미 쓰는 방식입니다.** KV 캐시 설정인 `swa_full`, `offload`, `unified`는 모두 컨텍스트 설정에서 KV 캐시 생성자까지 bool 인자로 하나씩 전달됩니다. 새 옵션도 같은 경로로 전달하면, 리뷰어는 "`swa_full`과 같은 방식"이라는 것을 바로 알아봅니다.
- **다른 방식은 더 짧지만 낯섭니다.**
  - `llama_memory_bufs`에서 처리하는 방식은 이 저장소에 없는 새 패턴입니다. 새 패턴은 그것이 맞는 설계인지부터 따로 검토받아야 합니다.
  - 모델 단위 설정은 KV 설정을 컨텍스트 파라미터에 두는 관례와 다릅니다. 같은 모델로 만든 모든 컨텍스트에 적용된다는 동작 차이도 있습니다.
- **리뷰 부담이 줄어듭니다.** 변경 줄 수는 늘었지만(생성자 인자 전달에 +55/-16줄), 늘어난 부분은 모두 같은 모양의 기계적 변경이라 빠르게 확인할 수 있습니다. 리뷰어가 깊이 판단해야 할 코드는 핵심 약 23줄로 한정됩니다(§11.5).
- **llama.cpp 기여 가이드에 맞습니다.** 가이드는 "기존 인프라를 재사용하고, 새 서브시스템이나 새 패턴을 만들지 말고, 주변 코드와 같은 모양으로 작성하라"고 요구합니다(AGENTS.md, skills/code-review/SKILL.md).

같은 원칙을 버퍼 타입, CLI 옵션, 테스트, 문서에도 적용했습니다. 각 변경이 따른 기존 코드는 §11.4에 정리했습니다.

### 11.2 사전 조사 (중복 작업 확인)

CONTRIBUTING.md에 따라 `gh search`로 업스트림의 이슈와 PR을 검색했습니다(2026-12-13). 같은 기능은 없었고, 관련 작업은 다음과 같습니다.

| PR | 내용 | 이번 작업과의 관계 |
|---|---|---|
| #21792 (open) | mmap 파일로 KV 캐시를 만들어 프로세스 재시작 후 이어 쓰기 | 목적이 다름(세션 유지). RAM 절약이 목표가 아니고, 파일 기반(`MAP_SHARED`)임 |
| #34060 (open) | `--hugepages`: CPU 버퍼에 `MADV_HUGEPAGE` 적용 | **같은 파일(`ggml-backend.cpp`)의 CPU 버퍼 할당 부분을 수정함.** 먼저 머지되면 충돌을 해결해야 함. 두 옵션을 같이 켰을 때의 동작(2MiB 단위 지연 할당)은 이슈에서 언급해야 함 |
| #27478, #22022 (open) | 큰 할당이나 mmap 경로에 THP 적용 | 간접 관련 (§5.3 THP) |

### 11.3 실험용 버전과 달라진 점

| 항목 | 실험용 버전 | 업스트림 제안 버전 |
|---|---|---|
| 켜는 방법 | 환경변수 `LLAMA_KV_VMEM=1` (KV 캐시 코드에서 `getenv`) | 컨텍스트 파라미터 + CLI 옵션 + `LLAMA_ARG_*` 환경변수 |
| ggml API 이름 | `ggml_backend_cpu_vmem_buffer_type()`, 버퍼 이름 `CPU_VMEM` | `ggml_backend_cpu_lazy_buffer_type()`, 버퍼 이름 `CPU_Lazy` |
| 적용 범위 | 기본 KV 캐시(`llama_kv_cache`)만 확인 | 모든 KV 캐시 종류: iswa, dsa, dsa-iswa, msa, dsv4, hybrid, hybrid-iswa, hybrid-idx |
| 지원하지 않는 OS | 조용히 기존 버퍼 사용 | 경고 로그를 남기고 옵션을 끔 |
| 로그 | 없음 | 컨텍스트 생성 시 `kv_lazy_alloc = true/false` 출력 |
| 테스트 | 없음 | `test-backend-tensor`에 추가 |
| 문서 | 없음 | CLI 옵션 표 (`tools/cli`, `completion`, `server` README) |

**의도적으로 제외한 것**
- **recurrent 메모리와 dsv4 압축 상태:** KV 버퍼가 아니라서 제외했습니다.
- **`attn_rot` 버퍼:** 회전 행렬로, 크기가 작습니다.
- **GPU에 올라간 KV:** CPU 버퍼일 때만 교체합니다.
- **llama-bench:** 공통 인자 파서를 쓰지 않아 옵션이 노출되지 않습니다(#34060도 같은 한계를 적어 둠).

### 11.4 기존 패턴을 따른 부분

새로운 구조를 만들지 않고, 모든 변경을 이미 있는 코드의 방식에 맞췄습니다. 리뷰 가이드가 요구하는 "기존 인프라 재사용, 주변 코드와 같은 모양"을 지키기 위해서입니다.

| 변경 | 따른 기존 패턴 | 위치 |
|---|---|---|
| 새 버퍼 타입 구조 | 기존 `CPU`, `CPU_Mapped` 버퍼 타입과 같은 구조: 함수 테이블(`ggml_backend_buffer_i`), 타입 객체(`ggml_backend_buffer_type`), `/* .name = */` 주석 형식, `GGML_UNUSED` | [ggml-backend.cpp](llama.cpp/ggml/src/ggml-backend.cpp) `ggml_backend_cpu_buffer_type()` 바로 아래 |
| 버퍼 함수 재사용 | `get_base`, `memset_tensor`, `set_tensor`, `get_tensor`, `cpy_tensor`, `get_alignment`, `is_host`는 기존 CPU 버퍼 함수를 그대로 사용. 새로 쓴 것은 `alloc`, `clear`, `free`, `get_name`뿐 | 같은 파일 |
| 플랫폼 분기 | 같은 파일의 `#ifdef _WIN32`, `#ifdef __APPLE__` 처럼 OS 전용 include와 코드를 `#ifdef`로 분리 | 같은 파일 |
| 공개 API 선언 | `ggml_backend_cpu_buffer_type()` 선언 바로 아래, 같은 `GGML_API` 형식 | [ggml-backend.h](llama.cpp/ggml/include/ggml-backend.h) |
| 컨텍스트 파라미터 | `swa_full`, `kv_unified`와 같은 "구조체 끝의 bool 묶음"에 추가 (llama.h 주석: 정렬 문제 때문에 bool은 끝에 모음) | [llama.h](llama.cpp/include/llama.h) |
| 기본값 | `llama_context_default_params()`의 `/*.name =*/` 위치 기반 초기화에 같은 순서로 추가 | [llama-context.cpp](llama.cpp/src/llama-context.cpp) |
| 내부 설정 복사와 로그 | `cparams.kv_unified = params.kv_unified;`와 `kv_unified = %s` 로그 바로 다음에 같은 형식으로 추가 | 같은 파일 |
| 생성자 인자 전달 | `swa_full`, `offload`처럼 bool 인자를 생성자마다 위치 인자로 전달. `offload` 바로 다음에 두고, 주석 라벨이 있는 호출부(`/* offload */`)에는 같은 라벨(`/* lazy_alloc */`) 사용 | KV 캐시 래퍼 9종, [llama-model.cpp](llama.cpp/src/llama-model.cpp) 18곳 |
| 버퍼 타입 선택 지점 | 기존 코드가 레이어별로 `buft`를 고르는 바로 그 자리에서 교체. 새 할당 경로를 만들지 않음 | [llama-kv-cache.cpp](llama.cpp/src/llama-kv-cache.cpp) |
| CLI 옵션 | `-kvu/--kv-unified`, `--no-kv-unified`처럼 켜기/끄기 쌍 + `set_env("LLAMA_ARG_...")`. 기본값 표시는 바로 아래 `--context-shift`/`--no-context-shift`와 같은 `(default: %s)` + `"enabled" : "disabled"` 형식 | [common/arg.cpp](llama.cpp/common/arg.cpp) |
| common 설정 | `common.h`의 `kv_unified` 옆에 필드 추가, `common_context_params_to_llama()`에서 복사 | [common.h](llama.cpp/common/common.h), [common.cpp](llama.cpp/common/common.cpp) |
| 경고 로그 | `LLAMA_LOG_WARN("%s: ...", __func__)` 형식 | llama-context.cpp |
| 문서 | README 옵션 표는 직접 쓰지 않고 `llama-gen-docs`로 생성. 생성기가 함께 바꾼 무관한 줄(다른 옵션 설명)은 되돌려 이번 옵션 한 줄만 남김 | tools/*/README.md |
| 테스트 | 새 테스트 파일을 만들지 않고 기존 [test-backend-tensor.cpp](llama.cpp/tests/test-backend-tensor.cpp)에 추가. 기존 도우미 `alloc_tensors`와 공통 테스트 세트 `test_buft`를 재사용하고, 출력도 기존 `PASSED/FAILED` 형식 | 같은 파일 |
| 코드 스타일 | AGENTS.md 규칙: ASCII만 사용, 주석 1~2줄, 줄을 억지로 끊지 않음. `git diff --check`와 비 ASCII 문자 검사로 확인 | 전체 |

### 11.5 변경량

`git diff --shortstat` 기준 **31개 파일, +207줄, -16줄**입니다. -16줄은 한 줄짜리 호출부(`v_trans, offload, unified, ...`)에 인자를 끼워 넣느라 기존 줄을 고친 것으로, 지운 기능은 없습니다.

| 역할 | 파일 | 추가 | 수정 |
|---|---|---:|---:|
| ggml 버퍼 타입 (핵심 로직) | ggml-backend.cpp, ggml-backend.h | 85 | 0 |
| 공개 API와 컨텍스트 설정 | llama.h, llama-cparams.h, llama-context.cpp | 11 | 0 |
| KV 버퍼 타입 선택 | llama-kv-cache.cpp | 4 | 0 |
| 생성자 인자 전달 (기계적 변경) | KV 캐시 래퍼 9종(.h/.cpp 17개), llama-model.cpp | 55 | 16 |
| CLI | arg.cpp, common.h, common.cpp | 10 | 0 |
| 문서 | tools/cli, completion, server README | 3 | 0 |
| 테스트 | test-backend-tensor.cpp | 39 | 1 |
| **합계** | **31개 파일** | **207** | **16** |

**리뷰어가 실제로 판단해야 할 코드**는 ggml 버퍼 타입의 약 10줄(`mmap`, `madvise`, `munmap`)과 KV 버퍼 선택 4줄, 컨텍스트 설정 9줄입니다. 나머지는 기존 패턴을 따르는 연결 코드, 문서, 테스트입니다.

### 11.6 검증

| 검증 | 환경 | 결과 |
|---|---|---|
| 전체 빌드 (`LLAMA_BUILD_TESTS=ON`) | Linux VM (GCC 15.2) | 경고·오류 없음 |
| 대체 분기 컴파일 | macOS (Apple clang, `-fsyntax-only`) | 통과. `ggml-backend.cpp`, `llama-context.cpp`, 테스트 |
| `test-backend-tensor` | Linux VM | `CPU PASSED`, **`CPU_Lazy PASSED`**, `MOCK PASSED` |
| 전체 `ctest` (`test-backend-ops` 제외) | Linux VM | 67개 중 65개 통과. 실패 2개는 환경 문제로 이번 변경과 무관: `test-tokenizers-ggml-vocabs`(어휘 파일이 git-lfs 포인터 상태), `test-conversion-fp8`(Python 의존성 없음) |
| **옵션을 켠 상태로 모든 아키텍처 테스트** | VM 사본에서만 기본값을 임시로 `true`로 바꿈 | `test-llama-archs` **151개 전부 통과**, 이 과정에서 `CPU_Lazy` 버퍼 **574회 할당** 확인(모든 KV 캐시 종류가 실제로 이 경로를 탐). context, 상태 저장, 스레드 안전성 테스트 8개도 통과. 확인 후 원래대로 되돌림 |
| CLI 옵션 | Linux VM | `--kv-lazy-alloc`, `--no-kv-lazy-alloc`, `LLAMA_ARG_KV_LAZY_ALLOC=1` 모두 동작 |
| 코드 스타일 | 로컬 | `git diff --check` 통과, 추가된 줄에 비 ASCII 문자 없음 |

### 11.7 업스트림 제안 버전 재측정

같은 VM, 같은 조건에서 `vattn` 변형만 `--kv-lazy-alloc` 옵션으로 바꿔 메모리 실험을 다시 돌렸습니다. 결과는 [notebooks/results_upstream/](notebooks/results_upstream/)에 있습니다.

| 실험 | baseline | 실험용 버전 (§4) | **업스트림 제안 버전** |
|---|---:|---:|---:|
| 02: `-c 32768` 최대 RssAnon | 1,849MiB | 844MiB | **844MiB** |
| 02: `-c 2048~32768` 최대 RssAnon 범위 | 903~1,849MiB | 840~844MiB | **840~844MiB** |
| 04: 1538MiB 한도에서 최대 `-c` | 15,360 | 131,072 이상 | **131,072 이상** (3/3 성공) |
| 06: 8슬롯 대기 RssAnon | 2,884MiB | 848MiB | **848MiB** |
| S2: 16 / 32슬롯 | 시작 실패 | 동작 | **동작** (대기 865 / 874MiB) |
| 출력 비교 (`-c` 4096/32768, 128토큰) | 기준 | 동일 | **md5 동일** |
| Perplexity (wikitext-2, 40 chunks) | 14.8702 ± 0.4187 | 14.8702 | **14.8702 ± 0.4187** |

- 할당 직후 `kv_est`는 이번 측정에서 baseline 1,018MiB, 업스트림 버전 10~12MiB로 §4.2보다 약 5~10MiB 높게 나왔습니다. 두 변형 모두 같은 정도로 올랐으므로, 바닥값(`-c 256` 실행)의 측정 편차 때문으로 판단합니다. 바닥값을 거치지 않는 최대 RssAnon은 §4.2와 1MiB 이내로 같습니다.
- 버퍼 코드가 실험용 버전과 같으므로, 속도는 §4.6 결과를 그대로 적용합니다(llama-bench가 이 옵션을 받지 못하는 문제도 있음).

#### 보충 재측정 (2026-12-15)

팀원의 검증 도구가 `kv-lazy-alloc` 브랜치에 합쳐진 뒤(PR #1), 정식 옵션으로 아직 측정하지 않았던 03, 05(출력·perplexity), S1을 같은 VM에서 측정했습니다. 같은 VM에서 팀원 도구도 실행했습니다. C++ 코드는 §11.5와 같습니다(`f5cb5cae0`, PR #1은 Python 도구만 추가). 결과는 [notebooks/results_upstream/](notebooks/results_upstream/), 실행 노트북은 [notebooks/runs_upstream/](notebooks/runs_upstream/), 팀원 도구 결과는 [notebooks/results_upstream/kv_lazy_alloc_tool/](notebooks/results_upstream/kv_lazy_alloc_tool/)에 있습니다.

| 실험 | baseline | 실험용 버전 (§4) | **업스트림 제안 버전** |
|---|---:|---:|---:|
| 03: `-fa on`, 4096토큰 생성 `kv_est` | 1,006MiB | 134.9MiB | **136.6MiB** (이론값 128.4MiB) |
| 03: `-fa off`, 4096토큰 생성 `kv_est` | 1,004MiB | 187.8MiB | **167.5MiB** |
| 05: 출력 비교 (3 프롬프트 × `-c` 4096/32768) | 기준 | 6/6 동일 | **6/6 동일** (길이 617/550/667자) |
| 05: Perplexity | 14.8702 ± 0.4187 | 14.8702 | **14.8702 ± 0.4187** |
| S1: 1538MiB 한도, `-c 131072` 실제 처리 | 11,126토큰 (`-c 12288`) | 11,126 성공, 약 14.5K OOM | **11,126 성공, 약 14.5K OOM** (최대 RssAnon 1,469MiB) |
| 팀원 도구 정확성 (입력 4종, 조건 5개 × 생략/끔/켬) | - | - | **5/5 PASS** (버퍼 이름 `CPU`/`CPU_Lazy` 확인 포함) |
| 팀원 도구 `-c 32768` 최대 RssAnon (끔 → 켬, 3회 중앙값) | 1,860MiB | - | **844MiB** (절약 1,016MiB) |

**생성 속도 (03, `llama-completion`, 3회 중앙값, tok/s)**

이번 측정은 같은 빌드 안의 편차가 작아서(§4.6의 ±20%와 달리) 조건별 비교가 가능했습니다.

| 생성 토큰 | `-fa on` baseline | `-fa on` 구현 | 비율 | `-fa off` baseline | `-fa off` 구현 | 비율 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 100.7 | 100.3 | 1.00 | 92.4 | 90.1 | 0.98 |
| 512 | 91.3 | 91.0 | 1.00 | 88.8 | 88.1 | 0.99 |
| 1,024 | 86.1 | 86.2 | 1.00 | 81.6 | 79.6 | 0.98 |
| 2,048 | 76.0 | 75.7 | 1.00 | 72.1 | 69.1 | 0.96 |
| 4,096 | 60.1 | 62.3 | 1.04 | 60.3 | 57.0 | 0.95 |

- **`-fa on`:** 모든 길이에서 차이가 1% 안팎입니다. 속도 저하가 없습니다.
- **`-fa off`:** 모든 길이에서 구현 쪽이 2~5% 느리고, 생성이 길수록 차이가 커집니다. 같은 구간에서 page fault가 baseline보다 2.7배 많습니다(4096토큰에서 85,914 대 31,310). 전치 V 캐시 때문에 토큰마다 새 페이지를 많이 건드리는 비용으로 보입니다(§4.3). 반복이 3회라 확정하려면 추가 측정이 필요하지만, 방향이 일관되므로 `-fa off`에서는 소폭 느려질 수 있다고 적는 것이 맞습니다. §4.6의 "느려지지 않음"은 `-fa on` 기준으로 한정합니다.
- 팀원 도구의 속도 비율(0.96~1.27)은 생성이 32토큰으로 짧아 편차가 커서 속도 판단에 쓰지 않았습니다.

**팀원 PR 설명의 수치와 다른 이유**

PR #1 설명에는 `-c 32768`에서 최대 RssAnon이 약 1,105MiB → 82MiB로 적혀 있습니다. 같은 도구를 이 VM에서 실행하면 1,860MiB → 844MiB입니다. 절약량(약 1,020MiB)은 같고 바닥값만 약 760MiB 다릅니다. 이 VM은 가중치를 재배치해 익명 메모리에 복사합니다(로그: `CPU_REPACK model buffer size = 762.55 MiB`, [buffers.log](notebooks/results_upstream/kv_lazy_alloc_tool/buffers.log)). 팀원 환경에서는 재배치가 일어나지 않아 가중치가 파일 매핑으로 남고 RssAnon에서 빠진 것으로 보입니다. 두 환경의 수치는 섞어 쓰지 않습니다.

### 11.8 PR 전에 기여자가 해야 할 일

llama.cpp 규칙상 다음 일은 AI가 대신할 수 없거나 대신해서는 안 됩니다.

1. **이슈를 먼저 열기:** 기능 제안은 PR보다 이슈가 먼저입니다(CONTRIBUTING.md). 문제(§4.2, §4.7 수치), 제안하는 옵션, #34060과의 관계를 **직접** 적어야 합니다.
2. **코드를 직접 이해하고 설명할 수 있는지 확인:** 특히 §11.5의 핵심 약 23줄입니다. "왜 `MADV_DONTNEED`이고 `MADV_FREE`가 아닌가", "왜 Linux만인가", "`MAP_NORESERVE`가 `overcommit_memory=2`에서 어떻게 되는가"에 AI 없이 답할 수 있어야 합니다.
3. **커밋 메시지와 PR 설명은 직접 작성:** AI가 쓴 PR 설명이나 커밋 메시지는 즉시 닫힙니다. AI 도움을 받았다면 PR 템플릿의 공개 항목에 적고, 커밋에는 `Assisted-by:`를 씁니다.
4. **공개 API 변경 정당화:** `llama.h` 구조체에 필드가 추가되므로(ABI 변경), 기존 수단으로는 안 되는 이유를 설명해야 합니다. 근거는 "`--fit`은 최대 길이를 줄이지만 이 옵션은 최대 길이를 유지한다"(§5.2)입니다.
5. **후속 과제 정리:** `seq_rm` 시 RAM 반환, llama-bench 지원, 전용 머신에서의 속도 측정, x86 측정.

---

## 부록 A. 구현 diff (실험용 버전)

```diff
diff --git a/ggml/include/ggml-backend.h b/ggml/include/ggml-backend.h
index afb86338a..7aaa624d8 100644
--- a/ggml/include/ggml-backend.h
+++ b/ggml/include/ggml-backend.h
@@ -473,6 +473,10 @@ extern "C" {
     GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
     GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);
 
+    // CPU buffer type with pages allocated on first write and released on clear(0)
+    // falls back to ggml_backend_cpu_buffer_type() on non-Linux systems
+    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_vmem_buffer_type(void);
+
 #ifdef  __cplusplus
 }
 #endif
diff --git a/ggml/src/ggml-backend.cpp b/ggml/src/ggml-backend.cpp
index 961990f85..34447b12d 100644
--- a/ggml/src/ggml-backend.cpp
+++ b/ggml/src/ggml-backend.cpp
@@ -28,6 +28,10 @@
 #include <sys/sysctl.h>
 #endif
 
+#ifdef __linux__
+#include <sys/mman.h>
+#endif
+
 
 // backend buffer type
 
@@ -2984,3 +2988,80 @@ ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size)
     GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
     return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
 }
+
+// CPU virtual memory buffer type: reserve address space, physical pages are allocated on first write
+
+#ifdef __linux__
+
+static void ggml_backend_cpu_vmem_buffer_free_buffer(ggml_backend_buffer_t buffer) {
+    GGML_ASSERT(buffer);
+    munmap(buffer->context, buffer->size);
+}
+
+static void ggml_backend_cpu_vmem_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
+    GGML_ASSERT(buffer);
+    // private anonymous pages read as zero after MADV_DONTNEED, and their memory is returned to the OS
+    if (value != 0 || madvise(buffer->context, buffer->size, MADV_DONTNEED) != 0) {
+        memset(buffer->context, value, buffer->size);
+    }
+}
+
+static const struct ggml_backend_buffer_i ggml_backend_cpu_vmem_buffer_i = {
+    /* .free_buffer     = */ ggml_backend_cpu_vmem_buffer_free_buffer,
+    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
+    /* .init_tensor     = */ NULL, // no initialization required
+    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
+    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
+    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
+    /* .set_tensor_2d   = */ NULL,
+    /* .get_tensor_2d   = */ NULL,
+    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
+    /* .clear           = */ ggml_backend_cpu_vmem_buffer_clear,
+    /* .reset           = */ NULL,
+    /* .set_tensor_n    = */ NULL,
+    /* .get_tensor_n    = */ NULL,
+    /* .cpy_tensor_n    = */ NULL,
+};
+
+static const char * ggml_backend_cpu_vmem_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
+    return "CPU_VMEM";
+
+    GGML_UNUSED(buft);
+}
+
+static ggml_backend_buffer_t ggml_backend_cpu_vmem_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
+    void * data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
+    if (data == MAP_FAILED) {
+        GGML_LOG_ERROR("%s: failed to reserve buffer of size %zu\n", __func__, size);
+        return NULL;
+    }
+
+    return ggml_backend_buffer_init(buft, ggml_backend_cpu_vmem_buffer_i, data, size);
+}
+
+ggml_backend_buffer_type_t ggml_backend_cpu_vmem_buffer_type(void) {
+    static struct ggml_backend_buffer_type ggml_backend_cpu_vmem_buffer_type = {
+        /* .iface   = */ {
+            /* .get_name            = */ ggml_backend_cpu_vmem_buffer_type_get_name,
+            /* .alloc_buffer        = */ ggml_backend_cpu_vmem_buffer_type_alloc_buffer,
+            /* .alloc_buffer_n      = */ NULL,
+            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
+            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
+            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
+            /* .get_alloc_size_n    = */ NULL,
+            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
+        },
+        /* .device  = */ NULL,
+        /* .context = */ NULL,
+    };
+
+    return &ggml_backend_cpu_vmem_buffer_type;
+}
+
+#else
+
+ggml_backend_buffer_type_t ggml_backend_cpu_vmem_buffer_type(void) {
+    return ggml_backend_cpu_buffer_type();
+}
+
+#endif
diff --git a/src/llama-kv-cache.cpp b/src/llama-kv-cache.cpp
index a1ec67e26..8305f1653 100644
--- a/src/llama-kv-cache.cpp
+++ b/src/llama-kv-cache.cpp
@@ -162,6 +162,10 @@ llama_kv_cache::llama_kv_cache(
 
     const bool is_mla = hparams.is_mla();
 
+    // experimental: reserve the host KV buffers and allocate pages on demand
+    const char * env_kv_vmem = getenv("LLAMA_KV_VMEM");
+    const bool kv_vmem = env_kv_vmem != nullptr && atoi(env_kv_vmem) != 0;
+
     for (uint32_t il = 0; il < n_layer; il++) {
         if (!hparams.has_kv(il)) {
             LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
@@ -220,6 +224,10 @@ llama_kv_cache::llama_kv_cache(
             dev_name = ggml_backend_dev_name(dev);
         }
 
+        if (kv_vmem && buft == ggml_backend_cpu_buffer_type()) {
+            buft = ggml_backend_cpu_vmem_buffer_type();
+        }
+
         LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);
 
         ggml_context * ctx = ctx_for_buft(buft);
```
