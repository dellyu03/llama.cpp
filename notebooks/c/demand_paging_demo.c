// 요구 페이징 확인용 데모 (README §4 실습의 측정 버전)
//
//   gcc -O2 -Wall demand_paging_demo.c -o demand_paging_demo
//   ./demand_paging_demo [size_mib] [step_mib]
//
// llama.cpp 두 방식을 그대로 흉내 낸다.
//   baseline : 버퍼 확보 → memset(0) 전체 (= ggml_backend_cpu_buffer_clear)
//   vattn    : mmap 예약 → 쓰는 만큼만 page fault → madvise(MADV_DONTNEED)
//
// 출력: 한 줄당 한 단계, 노트북에서 파싱하기 쉬운 key=value 형식
//   STEP phase=<..> label=<..> VmSize=<kB> VmRSS=<kB> RssAnon=<kB> minflt=<n> ms=<elapsed>

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static long status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    size_t n = strlen(key);
    while (f && fgets(line, sizeof line, f)) {
        if (strncmp(line, key, n) == 0 && line[n] == ':') {
            v = strtol(line + n + 1, NULL, 10);
            break;
        }
    }
    if (f) fclose(f);
    return v;
}

static void step(const char *phase, const char *label, double ms) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("STEP phase=%s label=%s VmSize=%ld VmRSS=%ld RssAnon=%ld minflt=%ld ms=%.3f\n",
           phase, label, status_kb("VmSize"), status_kb("VmRSS"), status_kb("RssAnon"),
           ru.ru_minflt, ms);
    fflush(stdout);
}

static char *reserve(size_t size) {
    char *p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    size_t size_mib = argc > 1 ? strtoul(argv[1], NULL, 10) : 1024;
    size_t step_mib = argc > 2 ? strtoul(argv[2], NULL, 10) : 128;
    size_t size = size_mib << 20;
    char label[64];
    double t;

    // ---- baseline: 확보 후 clear(0)으로 전체 0 기록
    step("baseline", "start", 0);
    t = now_ms();
    char *b = reserve(size);
    step("baseline", "reserved", now_ms() - t);
    t = now_ms();
    memset(b, 0, size);  // ggml_backend_cpu_buffer_clear 와 같은 동작
    step("baseline", "clear0_memset", now_ms() - t);
    munmap(b, size);
    step("baseline", "unmapped", 0);

    // ---- vattn: 예약 → 쓴 만큼만 → madvise 회수 → 0 읽기 확인
    t = now_ms();
    char *p = reserve(size);
    step("vattn", "reserved", now_ms() - t);
    for (size_t used = step_mib; used <= size_mib; used += step_mib) {
        t = now_ms();
        memset(p + ((used - step_mib) << 20), 1, step_mib << 20);  // KV 쓰기 흉내
        snprintf(label, sizeof label, "write_%zuMiB", used);
        step("vattn", label, now_ms() - t);
    }
    t = now_ms();
    madvise(p, size, MADV_DONTNEED);  // clear(0) 대체
    step("vattn", "clear0_madvise", now_ms() - t);

    // MADV_DONTNEED 이후 익명 private 매핑은 0으로 읽혀야 한다 (madvise(2))
    size_t nonzero = 0;
    for (size_t i = 0; i < size; i += 4096) nonzero += p[i] != 0;
    printf("CHECK zero_after_madvise=%s nonzero_pages=%zu\n", nonzero ? "FAIL" : "OK", nonzero);
    step("vattn", "after_zero_read", 0);  // 0 페이지 읽기는 RSS를 늘리지 않음

    munmap(p, size);
    step("vattn", "unmapped", 0);
    return nonzero != 0;
}
