"""입력 준비, llama-completion 실행, 메모리 측정과 결과 저장."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time


def load_cases():
    path = Path(__file__).with_name("cases.json")
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("테스트 입력이 없습니다.")
    return cases


def make_prompt(case):
    # 긴 입력은 본문만 반복하고 마지막 질문은 한 번만 붙인다.
    repeat = case.get("repeat", 1)
    suffix = case.get("suffix", "")
    return case["prompt"] * repeat + suffix


def make_command(args, case, mode, ctx, tokens, fa):
    command = [
        str(args.binary.resolve()),
        "-m", str(args.model),
        "-p", make_prompt(case),
        "-c", str(ctx), "-n", str(tokens),
        "-t", str(args.threads), "-ngl", "0",
        "-fa", fa, "--fit", "off",
        "--temp", "0", "--seed", "42", "--ignore-eos",
        "--no-warmup", "-no-cnv", "--no-display-prompt", "-lv", "4",
    ]
    # default에서는 옵션을 생략해야 실제 기본값을 검사할 수 있다.
    if mode == "on":
        command.append("--kv-lazy-alloc")
    elif mode == "off":
        command.append("--no-kv-lazy-alloc")
    elif mode != "default":
        raise ValueError("알 수 없는 모드입니다.")
    return command


def check_buffer(log, mode):
    expected_flag = "false"
    expected_buffer = "CPU"
    if mode == "on":
        expected_flag = "true"
        expected_buffer = "CPU_Lazy"

    flag = re.search(r"kv_lazy_alloc\s*=\s*(true|false)", log)
    if not flag or flag[1] != expected_flag:
        raise ValueError(f"{mode}: kv_lazy_alloc 설정을 확인하세요.")

    # 옵션 로그만 믿지 않고 실제로 선택된 버퍼도 검사한다.
    buffers = re.findall(r"\b(CPU(?:_Lazy)?)\s+KV buffer size", log)
    if not buffers:
        raise ValueError("CPU KV 버퍼 로그가 없습니다.")
    for name in buffers:
        if name != expected_buffer:
            raise ValueError(f"예상 버퍼 {expected_buffer}, 실제 버퍼 {name}")


def read_speed(log):
    # prompt eval time은 입력 처리, eval time은 답변 생성 시간이다.
    prompt = re.search(r"prompt eval time.*?/\s*(\d+) tokens", log)
    decode = re.search(r":\s+eval time\s*=.*?([\d.]+) tokens per second", log)
    if not prompt or not decode or float(decode[1]) <= 0:
        raise ValueError("입력 토큰 수 또는 생성 속도를 읽지 못했습니다.")
    return int(prompt[1]), float(decode[1])


def read_ram(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return None  # 읽기 직전에 프로세스가 끝난 경우
    for line in lines:
        if line.startswith("RssAnon:"):
            kib = int(line.split()[1])
            return kib / 1024
    return None


def track_peak(process, timeout):
    start = time.monotonic()
    peak = None
    try:
        while process.poll() is None:
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"{timeout}초 제한을 초과했습니다.")
            ram = read_ram(process.pid)
            if ram is not None and (peak is None or ram > peak):
                peak = ram
            time.sleep(0.01)
    finally:
        if process.poll() is None:
            process.kill()
    return peak


def run_once(args, case, mode, ctx, tokens, fa, trial):
    print(case["id"], mode, ctx, tokens, fa, trial, flush=True)
    command = make_command(args, case, mode, ctx, tokens, fa)
    env = os.environ.copy()
    for name in os.environ:
        if name.startswith("LLAMA_ARG_"):
            del env[name]

    # 답변과 로그를 따로 받아서 시간 정보가 답변 비교에 섞이지 않게 한다.
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
    start = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                              stdout=out, stderr=err) as process:
            peak = track_peak(process, args.timeout)
        seconds = time.monotonic() - start
        faults = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt - before
        out.seek(0)
        err.seek(0)
        answer = out.read()
        log = err.read().decode(errors="replace")

    if process.returncode != 0:
        raise RuntimeError(f"{mode} 실행 실패 ({process.returncode}): {log[-600:]}")
    if not answer.strip() or peak is None:
        raise ValueError("출력 또는 RAM 측정값이 없습니다.")
    check_buffer(log, mode)
    count, speed = read_speed(log)
    if count + tokens > ctx:
        raise ValueError("입력과 생성 길이의 합이 컨텍스트를 초과합니다.")

    row = {
        "case": case["id"], "mode": mode, "trial": trial,
        "ctx": ctx, "tokens": tokens, "fa": fa, "prompt_tokens": count,
        "peak_anon_mib": peak, "tokens_per_s": speed,
        "minor_faults": faults, "wall_s": round(seconds, 4),
        "sha256": hashlib.sha256(answer).hexdigest(),
    }
    save_row(args.out, row)
    return answer, row


def save_row(folder, row):
    path = folder / "runs.csv"
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def save_summary(args, results):
    report = {"model": args.model.name, "threads": args.threads, "results": results}
    path = args.out / "summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(results[-1], flush=True)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("양의 정수를 입력하세요.")
    return number


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("build/bin/llama-completion"))
    parser.add_argument("--out", type=Path, required=True, help="새 결과 폴더")
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--timeout", type=positive, default=600, help="실행별 제한 시간(초)")
    return parser


def prepare(parser, args):
    if not sys.platform.startswith("linux"):
        parser.error("Linux와 /proc이 필요합니다.")
    if not args.binary.is_file() or not args.model.is_file():
        parser.error("--binary와 --model 경로를 확인하세요.")
    if args.out.exists():
        parser.error("--out에 새 폴더 경로를 지정하세요.")
    args.out.mkdir(parents=True)
