"""같은 조건에서 지연 할당을 끄고 켜며 RAM과 속도를 비교한다."""
import math
from statistics import median

from runner import common_parser, load_cases, positive, prepare, run_once, save_summary


def summarize(rows):
    result = {}
    metrics = ["peak_anon_mib", "tokens_per_s", "minor_faults", "wall_s"]
    for mode in ["off", "on"]:
        for metric in metrics:
            values = []
            for row in rows:
                if row["mode"] == mode:
                    values.append(row[metric])
            result[mode + "_" + metric] = median(values)

    # RAM은 차이를, 속도는 비율을 비교한다.
    result["saved_mib"] = result["off_peak_anon_mib"] - result["on_peak_anon_mib"]
    result["speed_ratio"] = result["on_tokens_per_s"] / result["off_tokens_per_s"]
    return result


def measure_pair(args, case, ctx, tokens, fa, trial):
    # 두 번째 실행이 항상 같은 모드가 되지 않도록 순서를 바꾼다.
    if trial % 2 == 1:
        first, second = "off", "on"
    else:
        first, second = "on", "off"
    answer1, row1 = run_once(args, case, first, ctx, tokens, fa, trial)
    answer2, row2 = run_once(args, case, second, ctx, tokens, fa, trial)
    if answer1 != answer2:
        raise ValueError(f"{trial}회차에서 두 모드의 출력이 다릅니다.")
    return [row1, row2]


def benchmark(args, case, ctx, tokens, fa):
    result = {"case": case["id"], "ctx": ctx, "tokens": tokens, "fa": fa}
    rows = []
    try:
        for trial in range(1, args.repeats + 1):
            pair = measure_pair(args, case, ctx, tokens, fa, trial)
            rows.extend(pair)
        result.update(summarize(rows))
        minimum = args.min_saved_mib
        if minimum is not None and result["saved_mib"] < minimum:
            raise ValueError(f"RAM 절약량이 기준값 {minimum} MiB보다 작습니다.")
        result["status"] = "PASS"
    except (ValueError, OSError, RuntimeError) as error:
        result["status"] = "FAIL"
        result["error"] = str(error)
    return result


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--contexts", nargs="+", type=positive, default=[4096, 32768])
    parser.add_argument("--tokens", nargs="+", type=positive, default=[32])
    parser.add_argument("--fa", nargs="+", choices=["on", "off"], default=["on"])
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--min-saved-mib", type=float, help="조건별 최소 RAM 절약량")
    args = parser.parse_args()
    if min(args.tokens) < 2 or min(args.contexts) <= max(args.tokens):
        parser.error("생성 길이는 2 이상이고 컨텍스트 크기보다 작아야 합니다.")
    if args.min_saved_mib is not None and not math.isfinite(args.min_saved_mib):
        parser.error("절약량은 유한한 숫자여야 합니다.")
    prepare(parser, args)

    case = load_cases()[0]
    results = []
    exit_code = 0
    for ctx in args.contexts:
        for tokens in args.tokens:
            for fa in args.fa:
                result = benchmark(args, case, ctx, tokens, fa)
                results.append(result)
                save_summary(args, results)
                if result["status"] == "FAIL":
                    exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
