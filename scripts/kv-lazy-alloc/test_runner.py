"""모델이 없어도 실행할 수 있는 검증 도구 자체의 테스트."""
import unittest

from benchmark import summarize
from runner import check_buffer, make_prompt, read_speed
from test_correctness import same_answer


LOG = """llama_context: kv_lazy_alloc = true
llama_kv_cache: CPU_Lazy KV buffer size = 128.00 MiB
common_perf_print: prompt eval time = 123 ms / 11 tokens (1 ms per token, 999.00 tokens per second)
common_perf_print:        eval time = 420 ms / 31 runs (16 ms per token, 62.50 tokens per second)
"""


class TestRunner(unittest.TestCase):
    def test_long_prompt(self):
        case = {"prompt": "본문 ", "repeat": 2, "suffix": "질문"}
        self.assertEqual(make_prompt(case), "본문 본문 질문")

    def test_generation_speed(self):
        self.assertEqual(read_speed(LOG), (11, 62.5))

    def test_default_is_off(self):
        disabled = LOG.replace("true", "false").replace("CPU_Lazy", "CPU")
        for mode in ["default", "off"]:
            check_buffer(disabled, mode)
            with self.assertRaises(ValueError):
                check_buffer(LOG, mode)

    def test_wrong_buffer(self):
        with self.assertRaises(ValueError):
            check_buffer(LOG.replace("CPU_Lazy", "CPU"), "on")

    def test_missing_speed(self):
        with self.assertRaises(ValueError):
            read_speed("no performance data")

    def test_output(self):
        self.assertTrue(same_answer(b"yes", b"yes", b"yes"))
        self.assertFalse(same_answer(b"yes", b"yes ", b"yes"))

    def test_median_and_ratio(self):
        rows = []
        for mode, speed, peaks in [("off", 40, [90, 100, 500]), ("on", 30, [10, 30, 20])]:
            for peak in peaks:
                row = {"mode": mode, "peak_anon_mib": peak, "tokens_per_s": speed,
                       "minor_faults": 12, "wall_s": 2}
                rows.append(row)
        result = summarize(rows)
        self.assertEqual(result["saved_mib"], 80)
        self.assertEqual(result["speed_ratio"], 0.75)


if __name__ == "__main__":
    unittest.main()
