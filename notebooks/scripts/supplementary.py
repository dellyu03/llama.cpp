import sys, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from vattn_lab import config, analysis, runner
from vattn_lab.runner import MiB, completion_args, run_measured
which = sys.argv[1]
if which == "A":
    # same limit as notebook 04, -c 131072, prompt length grows until OOM
    limit = config.model_path().stat().st_size + 768 * MiB
    text = config.wikitext_path().read_text()
    rows = []
    for v in (sys.argv[2:] or ["vattn", "baseline"]):
        for ctx, n_tok in ([(131072, n) for n in (4096, 8192, 12288, 16384, 20480)] if v == "vattn" else [(c, n) for c, n in ((8192, 4096), (10240, 8192), (12288, 8192), (12288, 12288), (14336, 12288))]):
            p = config.DATA_DIR / f"prompt_{n_tok}.txt"
            p.write_text(text[: n_tok * 4])
            args = completion_args(ctx, 8, prompt="x", extra=("-lm", "none", "-fa", "on"))
            i = args.index("-p"); args[i:i + 2] = ["-f", str(p)]
            r = run_measured(v, "llama-completion", args, mem_limit=limit, timeout=3600)
            s = r.summary()
            rows.append({"variant": v, "ctx": ctx, "target_tokens": n_tok, "prompt_tokens": s.get("prompt_tokens"),
                         "ok": r.ok, "killed": r.killed, "peak_RssAnon_MiB": s["peak_RssAnon"] / MiB,
                         "peak_VmSize_MiB": s["peak_VmSize"] / MiB, "wall_s": s.get("wall_s")})
            print(rows[-1], flush=True)
            if not r.ok and v == "vattn":
                break
    analysis.save(pd.DataFrame(rows), "S1_real_tokens_under_limit" + ("_" + "_".join(sys.argv[2:]) if sys.argv[2:] else ""), {"mem_limit": limit, "fa": "on", "lm": "none"})
else:
    rows = []
    for np_ in (16, 32):
        for v in ["baseline", "vattn"]:
            args = ["-m", str(config.model_path()), "-c", str(8192 * np_), "-np", str(np_), "-t", str(config.THREADS),
                    "-ngl", "0", "--fit", "off", "--no-warmup", "-lv", "4"]
            row = {"np": np_, "variant": v}
            try:
                with runner.Server(v, args) as srv:
                    idle = srv.snapshot()
                    with ThreadPoolExecutor(np_) as ex:
                        list(ex.map(lambda _: srv.complete(config.SHORT_PROMPT, 64), range(np_)))
                    after = srv.snapshot()
                row.update(ok=True, kv_cpu_mib=srv.result.kv_cpu_bytes / MiB,
                           idle_RssAnon=idle.get("RssAnon", 0) / MiB, after_RssAnon=after.get("RssAnon", 0) / MiB,
                           idle_VmSize=idle.get("VmSize", 0) / MiB)
            except Exception as e:
                row.update(ok=False, error=str(e)[:200])
            rows.append(row); print(row, flush=True)
    analysis.save(pd.DataFrame(rows), "S2_server_many_slots", {"ctx_per_slot": 8192, "n_predict": 64})
