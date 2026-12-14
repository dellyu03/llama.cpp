# CPU KV 캐시 지연 할당 테스트

`--kv-lazy-alloc`을 켜면 CPU에서 KV 캐시에 데이터를 쓸 때 필요한 만큼 RAM을 할당한다. 이 도구는 같은 모델과 실행 파일로 다음 두 가지를 확인한다.

1. **출력 비교** — 옵션을 생략하거나 끄거나 켰을 때 같은 입력에 같은 답변이 나오는가?
2. **성능 측정** — 옵션을 켰을 때 RAM 사용량과 토큰 생성 속도가 얼마나 달라지는가?

## 코드를 읽는 순서

| 순서 | 파일과 함수 | 확인할 내용 |
|---|---|---|
| 1 | [cases.json](cases.json) | 어떤 문장을 입력하고 Flash Attention(FA)을 켜거나 끌지 정한다. |
| 2 | [runner.py](runner.py)의 make_prompt, make_command | 입력을 완성하고 한 번 실행할 명령어를 만든다. |
| 3 | [test_correctness.py](test_correctness.py)의 check_case, same_answer | 기본값, 꺼짐, 켜짐을 차례로 실행하고 세 답변을 비교한다. |
| 4 | runner.py의 run_once, track_peak, read_ram | 실행 중 약 10ms마다 RAM을 읽고 가장 큰 값을 기억한다. |
| 5 | [benchmark.py](benchmark.py)의 measure_pair, summarize | 켜짐과 꺼짐을 한 쌍으로 측정하고 중앙값 차이를 계산한다. runner.py의 save_row와 save_summary가 결과를 기록한다. |
| 6 | [test_runner.py](test_runner.py) | 가짜 로그와 작은 숫자 예제로 함수들이 의도대로 작동하는지 검사한다. |

예를 들어 첫 번째 입력은 `fa`가 `["on", "off"]`라서 두 번 검사한다. 여기서 **fa는 Flash Attention**, **mode는 KV 지연 할당**이다. fa를 한 값으로 고정한 상태에서 mode만 바꿔야 두 방식의 차이를 볼 수 있다.

## 1. 준비하기

Linux에서 Python 3.9 이상과 `/proc`을 읽을 수 있는 환경이 필요하다. Python 패키지는 추가로 설치할 필요가 없다. 예시는 Llama 3.2 1B Instruct Q4_K_M 모델로 검증했다. 모델 파일은 직접 준비한다.

저장소 최상위 폴더에서 다음 명령을 실행한다. 이미 이 브랜치를 빌드했다면 처음 두 줄은 건너뛸 수 있다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON
cmake --build build --target llama-completion test-backend-tensor -j 2
build/bin/test-backend-tensor
python3 scripts/kv-lazy-alloc/test_runner.py
```

- `test-backend-tensor`는 기존 C++ 테스트다. 메모리 버퍼를 지정한 값으로 채울 수 있는지 등을 검사한다.
- [test_runner.py](test_runner.py)는 우리가 쓸 측정 도구가 로그를 정확히 읽고, 출력 차이를 감지하고, 중앙값을 계산하는지 확인한다. 모델 없이 실행할 수 있다.

## 2. 같은 답변이 나오는지 확인하기

아래에서 모델 파일 경로를 자신의 환경에 맞게 바꾼다. 이후 명령도 같은 터미널에서 실행한다.

```bash
MODEL=/path/to/model.gguf
TOOLS=scripts/kv-lazy-alloc
python3 "$TOOLS/test_correctness.py" --model "$MODEL" --out /tmp/kv-check
```

[입력 모음](cases.json)에는 영어, 한국어, Python 코드, 긴 문장 네 가지가 있다. 긴 입력은 같은 문장을 128번 반복하고 끝에 질문을 한 번 붙인다. 각 입력은 최대 길이 4,096에서 32토큰 생성을 요청한다. 네 입력 모두 Flash Attention을 켜서 검사하고, 영어는 끈 상태에서도 한 번 더 검사한다.

[출력 비교 프로그램](test_correctness.py)은 각 조건에서 아래 세 가지 모드를 실행한다.

| 모드 | 실행 옵션 | 로그에서 확인할 버퍼 |
|---|---|---|
| default | 생략 | CPU |
| off | `--no-kv-lazy-alloc` | CPU |
| on | `--kv-lazy-alloc` | CPU_Lazy |

예를 들어 옵션을 켰는데 실제 버퍼가 CPU라면 답변이 같아도 실패한다. 기능이 적용되지 않은 상태에서 같은 방식끼리 비교하는 일을 막기 위해서다.

모든 실행이 정상 종료되고, 설정과 버퍼 이름이 예상과 일치하고, 측정값이 있으며, 비어 있지 않은 표준 출력이 세 모드에서 바이트 단위로 같으면 **PASS**다. 답변의 사실 여부는 평가하지 않는다.

## 3. RAM 사용량과 생성 속도 비교하기

먼저 짧은 답변을 생성하면서 최대 컨텍스트 길이만 바꾼다.

```bash
python3 "$TOOLS/benchmark.py" --model "$MODEL" --out /tmp/kv-context \
    --contexts 2048 4096 8192 16384 32768 --tokens 32 --repeats 3
```

다음에는 최대 길이를 고정하고 실제 생성 길이와 Flash Attention 설정을 바꾼다. 4,096토큰 생성까지 포함하므로 시간이 더 걸린다.

```bash
python3 "$TOOLS/benchmark.py" --model "$MODEL" --out /tmp/kv-growth \
    --contexts 32768 --tokens 128 512 1024 2048 4096 --fa on off --repeats 3
```

[성능 측정 프로그램](benchmark.py)은 첫 번째 영어 입력을 사용한다. 매회 off와 on의 출력이 같은지 비교하고, 한쪽이 항상 먼저 실행되지 않도록 순서를 번갈아 바꾼다. 각 모드의 측정값은 중앙값으로 요약한다.

**성능 측정에서 PASS가 곧 RAM 절약을 뜻하지는 않는다.** 예를 들어 각 조건에서 최소 10MiB 절약을 요구하려면 명령 끝에 `--min-saved-mib 10`을 추가한다. 기준을 생략하면 메모리 차이와 속도는 기록만 한다. 모델과 입력에 맞춰 기준을 정한다.

예를 들어 꺼짐 RAM이 90, 100, 500MiB이고 켜짐 RAM이 10, 30, 20MiB라면 각각 정렬한 가운데 값은 100과 20이다. 따라서 절약량은 100 − 20 = 80MiB다. 이 예시를 단위 테스트의 `test_median_and_ratio`에서 직접 확인할 수 있다.

## 4. 결과 읽기

`--out`으로 지정한 폴더에 두 파일이 생긴다. 이전 기록을 보호하기 위해 이미 존재하는 폴더는 사용할 수 없다.

| 파일 | 확인할 내용 |
|---|---|
| `summary.json` | 조건별 PASS 또는 FAIL, 실패 이유, 성능 측정의 중앙값과 비교 결과 |
| `runs.csv` | 측정에 성공한 개별 실행의 수치와 출력의 SHA-256 해시. 이후 출력 비교에서 실패한 실행도 포함될 수 있다. |

| 항목 | 읽는 방법 |
|---|---|
| `peak_anon_mib` | 약 10ms마다 읽은 프로세스의 RssAnon 중 가장 큰 값. KV 이외의 익명 메모리도 포함하며 순간적인 최고점은 놓칠 수 있다. |
| `saved_mib` | off의 최대 RssAnon 중앙값에서 on의 중앙값을 뺀 값. 양수이면 메모리를 절약했다. |
| `tokens_per_s` | 입력 처리 시간을 제외한 초당 생성 토큰 수 |
| `speed_ratio` | on의 생성 속도 중앙값을 off의 중앙값으로 나눈 값. 1이면 같고 1.05이면 측정상 5% 빠르다. |
| `minor_faults` | 실행 중 자식 프로세스의 경미한 페이지 폴트 누적값이 증가한 횟수 |
| `wall_s` | 실행 시작부터 종료까지 걸린 초. 모델을 불러오는 시간도 포함한다. |

종료 코드 0은 전체 통과, 1은 검사 실패, 2는 실행 인자 오류를 뜻한다. 검사에 실패하면 그 조건의 남은 반복은 건너뛰고 다음 조건으로 넘어간다. 로그 형식이 바뀌면 필요한 측정값을 읽지 못해 실패할 수 있다.

## 5. 실험 조건과 주의사항

- CPU 전용으로 실행하며 난수 시드는 42, 온도는 0이다. 대화 템플릿, 입력 문장 출력, 사전 예열을 끄고 종료 토큰을 무시한다. 외부 설정의 영향을 줄이기 위해 자식 프로세스에서 `LLAMA_ARG_*` 환경변수를 제외한다.
- 실행 파일은 `--binary`, CPU 스레드 수는 `--threads`(기본 4), 프로세스별 제한 시간은 `--timeout`(기본 600초)으로 바꿀 수 있다.
- 도구가 RAM 사용량을 제한하지 않으므로 기존 방식으로도 실행 가능한 모델과 컨텍스트 크기를 선택한다. 속도 차이를 해석하기 전에 다른 작업의 부하와 반복별 편차를 확인한다.
