import json, pandas as pd
from vattn_lab import config, analysis
from vattn_lab.runner import run_measured
DEPTHS = "0,4096"; rows = []
for rnd, v in enumerate(["baseline", "vattn"] * 3):
    r = run_measured(v, "llama-bench", ["-m", str(config.model_path()), "-p", "512", "-n", "128", "-d", DEPTHS,
                                        "-r", str(config.REPS), "-t", str(config.THREADS), "-ngl", "0", "-o", "json"], timeout=3600)
    for row in json.loads(r.stdout):
        test = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg{row['n_gen']}"
        rows.append({"variant": v, "round": rnd // 2, "test": test, "depth": row.get("n_depth", 0),
                     "avg_ts": row["avg_ts"], "stddev_ts": row["stddev_ts"]})
    print(rows[-4:], flush=True)
b = pd.DataFrame(rows)
analysis.save(b, "05_bench", {"depths": DEPTHS, "reps": config.REPS,
              "note": "구현 후 재측정: 노트북 1차 측정 표준편차가 커서 baseline/vattn 교대로 3라운드"})
print(b.pivot_table(index=["test", "depth"], columns=["variant", "round"], values="avg_ts").round(1).to_string())
