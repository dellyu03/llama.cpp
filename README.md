# vattention-contribute

**llama.cpp를 활용한 vAttention 기법 Linux CPU 구현**

> llama.cpp의 CPU KV 캐시가 **"최대 길이만큼 미리"** 가 아니라 **"실제로 쓴 만큼만"** RAM을 차지하도록, ggml에 요구 페이징(demand paging) 기반 CPU 버퍼를 추가합니다.

| 항목 | 내용 |
|---|---|
| 과목 | 오픈소스 소프트웨어 (Linux, DevOps) 기말 프로젝트 |
| 팀 | 유승환, 최유림 |
| 대상 오픈소스 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (내부의 `ggml` 포함) |
| 포크 | [dellyu03/llama.cpp](https://github.com/dellyu03/llama.cpp) → `./llama.cpp` |
| 근거 논문 | vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention (ASPLOS '25) |
| 언어 / 플랫폼 | C/C++ / Linux (CPU) |

---

## 1. 문제

llama.cpp는 CPU에서 KV 캐시(이전 토큰의 계산 결과를 저장하는 공간)를 만들 때 다음처럼 동작합니다.

1. **최대 컨텍스트 크기만큼** 버퍼를 `ggml_aligned_malloc()`으로 확보합니다.
2. 패딩의 NaN을 막으려고 `clear(0)`으로 **버퍼 전체에 0을 기록**합니다.
3. 모든 페이지에 쓰기가 일어났으므로 Linux가 **전체 페이지에 실제 RAM을 연결**합니다.

그래서 대화가 짧아도 KV 캐시가 시작부터 최대 크기만큼 RAM을 차지합니다.

```
최대 컨텍스트 32,768, 짧게 대화한 직후 (Llama 3 8B, 토큰당 KV ≈ 128KB → 최대 ≈ 4GB)

[현재]    VmSize ≈ 9.8GB   VmRSS ≈ 9.2GB   ← KV 4GB까지 전부 실제 점유
[목표]    VmSize ≈ 9.8GB   VmRSS ≈ 5.1GB   ← 예약은 같고 실제 점유만 줄어듦
```

*(위 수치는 팀 가이드의 예상치이며, 실험으로 확인할 대상입니다.)*

## 2. 근거: vAttention (ASPLOS 2025)

| | PagedAttention (vLLM) | **vAttention** |
|---|---|---|
| KV 캐시의 가상 주소 | 블록 단위로 흩어짐 (비연속) | **연속** |
| 물리 메모리 할당 | 필요할 때 블록 단위 | 필요할 때 페이지 단위 |
| 블록 테이블 관리 | 서빙 프레임워크가 직접 구현 | 필요 없음 (OS/드라이버가 관리) |
| 어텐션 커널 | 페이징용으로 다시 작성 필요 | **수정 없이 그대로 사용** |

논문의 핵심은 **가상 메모리 예약과 물리 메모리 할당을 분리**하는 것입니다. KV 캐시용 연속 가상 주소는 미리 크게 잡아 두고, 물리 메모리는 실제로 쓰는 시점에 연결합니다. 이렇게 하면 단편화는 막으면서 가상 주소의 연속성은 유지되고, 기존 커널을 그대로 쓸 수 있습니다. 논문 기준 처리량은 PagedAttention 기반 커널보다 최대 1.23배 높습니다.

**GPU와 CPU의 차이.** GPU의 `cudaMalloc`은 가상 메모리와 물리 메모리를 한 번에 할당하기 때문에, 논문은 CUDA VMM API(`cuMemAddressReserve`, `cuMemMap` 등)로 요구 페이징을 직접 구현했습니다. 또 API 지연을 숨기기 위한 최적화(§6.1)와 2MB 페이지 단편화를 줄이기 위한 드라이버 수정(§6.2)이 추가로 필요했습니다.
**Linux CPU에는 요구 페이징이 커널에 이미 있으므로**, 같은 아이디어를 `mmap` / `madvise` / `munmap` 세 개의 시스템 콜로 적용할 수 있습니다.

## 3. 설계

```
[llama.cpp]  CPU KV 캐시  ──(버퍼 타입 선택)──▶  새 요구 페이징 버퍼 사용
     │
[ggml]       새 CPU 버퍼 타입               ◀── 핵심 구현
     │         alloc  : mmap()  연속 가상 주소만 예약 (RAM 0)
     │         clear(0): madvise(MADV_DONTNEED)  0 기록 대신 페이지 회수
     │         free   : munmap()
     ▼
[Linux]      기존 요구 페이징 (커널 수정 없음)
               첫 KV 쓰기 → page fault → 해당 페이지에만 RAM 연결
```

| 동작 | 기존 (`ggml_backend_cpu_buffer_type`) | 추가 (요구 페이징 버퍼) |
|---|---|---|
| 확보 | `ggml_aligned_malloc(size)` | `mmap(NULL, size, PROT_READ\|PROT_WRITE, MAP_PRIVATE\|MAP_ANONYMOUS\|MAP_NORESERVE, -1, 0)` |
| `clear(0)` | `memset(data, 0, size)`: 전체 페이지 접근 | `madvise(MADV_DONTNEED)`: 다음 읽기 때 0 페이지가 보장됨 |
| 해제 | `ggml_aligned_free` | `munmap` |
| 계산 경로 | 연속 배열 | **동일** (연속 배열 그대로, 계산 코드 수정 없음) |

**변경 범위:** llama.cpp와 ggml만 수정합니다. 커널, 모델 구조, 어텐션 계산 코드는 바꾸지 않습니다.

### 3.1 코드 진입점 (`./llama.cpp` 기준)

| 위치 | 내용 |
|---|---|
| [ggml/src/ggml-backend.cpp:2867](llama.cpp/ggml/src/ggml-backend.cpp#L2867) | `ggml_backend_cpu_buffer_clear`: `memset` 전체 0 기록 |
| [ggml/src/ggml-backend.cpp:2916](llama.cpp/ggml/src/ggml-backend.cpp#L2916) | `ggml_backend_cpu_buffer_type_alloc_buffer`: `ggml_aligned_malloc` |
| [ggml/src/ggml-backend.cpp:2939](llama.cpp/ggml/src/ggml-backend.cpp#L2939) | `ggml_backend_cpu_buffer_type()`: 새 버퍼 타입을 같은 형태로 추가할 위치 |
| [src/llama-kv-cache.cpp:214](llama.cpp/src/llama-kv-cache.cpp#L214) | 레이어별 KV 버퍼 타입 선택 (`offload`가 아니면 CPU 버퍼) |
| [src/llama-memory.cpp:89](llama.cpp/src/llama-memory.cpp#L89) | `llama_memory_bufs::emplace`: 할당 직후 `ggml_backend_buffer_clear(buf, 0)` |
| [src/llama-kv-cache.cpp:427](llama.cpp/src/llama-kv-cache.cpp#L427) | `llama_kv_cache::clear(bool data)`: 대화 리셋 시 다시 전체 0 기록 |
| [tests/test-alloc.cpp](llama.cpp/tests/test-alloc.cpp) | 기존 할당자 테스트 (재사용 대상) |

## 4. 검증 계획

같은 모델, 같은 입력, 같은 CPU 설정, 같은 RAM 한도에서 **기존 버퍼와 새 버퍼를 5회씩 실행**하고, 중앙값과 편차를 비교합니다.

실험 노트북은 [notebooks/](notebooks/README.md)에 있습니다 (Poetry, Linux에서 실행).

| 측정 항목 | 방법 | 확인하려는 것 |
|---|---|---|
| RAM 사용량 | `/proc/<pid>/status`의 `VmSize`/`VmRSS`, `mincore()` 상주 페이지 수 | 예약량은 그대로이고 실제 점유만 줄어드는지 |
| 페이지 배정 | page fault 횟수 | 접근한 페이지에만 RAM이 연결되는지 |
| 토큰 수 비례성 | 생성 중 RSS 추이 | RSS가 토큰 수에 비례해 늘어나는지 |
| 설정 독립성 | `-c`(최대 컨텍스트)를 바꿔 가며 측정 | 시작 직후 RSS가 최대 길이 설정과 무관해지는지 |
| 동시 대화 | `llama-server` 다중 슬롯 | 동시 대화가 여러 개일 때 절감 폭 |
| **컨텍스트 한도 (핵심 지표)** | cgroup으로 RAM 제한을 걸고 컨텍스트를 단계적으로 증가 | 같은 RAM에서 더 긴 컨텍스트를 수용하는지 |
| 출력 정확성 | 생성 문장 비교, `llama-perplexity` | 출력이 완전히 같은지 |
| 속도 | `llama-bench` (tokens/s) | 느려지지 않는지, page fault 비용은 얼마인지 |

**요구 페이징 확인용 실습** (팀 가이드 부록, Linux에서 실행):

```c
// demo.c — gcc demo.c -o demo && ./demo
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <sys/mman.h>

static void show(const char *label) {
    char cmd[128];
    snprintf(cmd, sizeof cmd, "grep -E 'VmSize|VmRSS' /proc/%d/status", getpid());
    printf("--- %s\n", label); fflush(stdout); system(cmd);
}

int main(void) {
    size_t size = 1UL << 30;                                    // 1GB
    char *p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    show("1GB 예약 직후");                                      // VmRSS ≈ 0
    memset(p, 1, 100UL << 20);                                  // 앞쪽 100MB만 사용
    show("100MB 사용 후");                                      // VmRSS ≈ 100MB
    madvise(p, size, MADV_DONTNEED);                            // 전부 반납
    show("반납 후");                                            // VmRSS ≈ 0
    printf("반납 후 p[0] = %d (0이어야 함)\n", p[0]);
    munmap(p, size);
    return 0;
}
```

## 5. 기대 효과와 한계

**효과가 큰 경우:** 최대 컨텍스트는 크게 잡았지만 실제 대화가 짧을 때, 서버에서 동시 대화가 여러 개일 때, 8~16GB 메모리의 기기, 다른 프로그램과 메모리를 나눠 써야 할 때

| 한계 | 설명 |
|---|---|
| 컨텍스트가 꽉 차면 | 결국 모든 페이지를 쓰므로 최종 점유량은 같고, RAM을 차지하는 시점만 늦춰짐 |
| 모델 파일이 RAM보다 크면 | 해결되지 않음 (KV 낭비를 줄이는 것이지 모델 크기를 줄이는 것이 아님) |
| KV 레이아웃 | 저장 방식에 따라 일부 설정에서는 RSS가 매끄럽지 않고 계단식으로 늘어날 수 있음 (측정으로 확인) |
| 속도 | 빨라지는 것이 목표가 아님. **"느려지지 않음"을 보이는 것**이 목표 |

## 6. 예상 기여량

| 단계 | 내용 | 예상 LOC |
|---|---|---|
| **1차 목표: 기본 메모리 관리** | 연속 가상 주소 예약, Linux 요구 페이징 버퍼, KV 캐시 연결 (구현 143–163) + 전용 검증 코드(RSS, 페이지 상주, `madvise` 회수, `clear(0)` 후 0 읽기) 100 | **243–263** |
| 확장: 요청별 회수·재사용 정책 | 논문 §6.1.2 deferred reclamation 대응 | +140–270 |
| 확장: page fault 지연 완화·중첩 | 논문 §6.1.1 대응 | +140–280 |
| 확장: 페이지 크기 / THP 대응 | 논문 §6.2 대응 | +45–90 |
| **CPU 대응 최적화 전체** | | **약 570–900** |

GPU 전용(CUDA, 드라이버) 구현은 범위에서 제외합니다. 기존 테스트와 CI 실행분은 LOC에 포함하지 않았습니다.

## 7. 일정 (6주)

| 주차 | 할 일 |
|---|---|
| 1 | Linux VM 구축, llama.cpp 빌드, 기준선 측정, 버퍼 할당 코드 읽기, 업스트림 중복 이슈/PR 검색 |
| 2 | ggml에 요구 페이징 CPU 버퍼 타입 구현 + 테스트 |
| 3 | KV 캐시가 새 버퍼를 쓰도록 연결, 출력이 같은지 확인 |
| 4 | RSS를 보여주는 로그 기능 추가, 설정별 동작 확인 |
| 5 | 전체 실험, 그래프 정리 |
| 6 | 문서화, 업스트림 제안(Issue/Discussion → PR), 발표 준비 |

## 8. 업스트림 기여 조건 (llama.cpp `CONTRIBUTING.md`)

- [ ] 기존 이슈, 토론, PR에 중복이 없는지 검색
- [ ] 새 기능은 먼저 이슈로 제안
- [ ] 로컬에서 전체 CI 실행
- [ ] `llama-perplexity`, `llama-bench`로 품질과 성능 저하 여부 확인
- [ ] ggml 소스를 수정했으므로 `test-backend-ops` 실행 (서로 다른 ggml 백엔드 2개 필요)
- [ ] AI 사용 관련 기여 규정 확인

## 9. 빌드 (Linux)

```bash
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/llama-cli -m <model.gguf> -c 32768 -p "안녕?"
```

## 10. 저장소 구조

```
.
├── README.md
├── Report.md                # 실험 보고서 (구현 전후 비교)
├── Doxyfile                 # llama.cpp 코드 문서(Doxygen) 생성 설정
├── llama.cpp/               # 포크한 llama.cpp (ggml 포함)
├── notebooks/               # 실험 노트북 (Poetry 프로젝트, §4 검증 계획)
└── docs/
    ├── vAttention_paper.pdf                 # 근거 논문 (ASPLOS '25)
    ├── C289039_..._주제발표.pdf              # 주제 발표 자료
    ├── TEAM_GUIDE.pdf                       # 팀원용 프로젝트 가이드
    └── html/                                # Doxygen 출력
```

**기준 코드:** 발표 자료의 LOC 추정은 llama.cpp `1c5ed70` 기준입니다. 로컬 포크는 그 이후 커밋인 `3b4d6ab3f`이며, 위 코드 위치의 줄 번호는 로컬 포크 기준입니다.

## 참고

- R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, A. Panwar. *vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention.* ASPLOS '25. [doi:10.1145/3669940.3707256](https://doi.org/10.1145/3669940.3707256) · [arXiv:2405.04437](https://arxiv.org/abs/2405.04437)
- W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP '23.
- Linux man-pages: `mmap(2)`, `madvise(2)`, `munmap(2)`, `mincore(2)`, `proc(5)`
