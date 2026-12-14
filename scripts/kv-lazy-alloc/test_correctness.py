"""같은 질문에 세 모드가 같은 답변을 내는지 확인한다."""
from runner import common_parser, load_cases, prepare, run_once, save_summary


def same_answer(default, off, on):
    return default == off and off == on


def check_case(args, case, fa):
    # 컨텍스트 4096, 생성 32토큰, 각 모드 1회로 고정한다.
    default, _ = run_once(args, case, "default", 4096, 32, fa, 1)
    off, _ = run_once(args, case, "off", 4096, 32, fa, 1)
    on, _ = run_once(args, case, "on", 4096, 32, fa, 1)
    if not same_answer(default, off, on):
        raise ValueError("세 모드의 출력이 서로 다릅니다.")


def main():
    parser = common_parser(__doc__)
    args = parser.parse_args()
    prepare(parser, args)
    results = []
    exit_code = 0
    for case in load_cases():
        for fa in case["fa"]:
            result = {"case": case["id"], "ctx": 4096, "tokens": 32, "fa": fa}
            try:
                check_case(args, case, fa)
                result["status"] = "PASS"
            except (ValueError, OSError, RuntimeError) as error:
                result["status"] = "FAIL"
                result["error"] = str(error)
                exit_code = 1
            results.append(result)
            save_summary(args, results)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
