"""Run the 5-model matrix with measure.py and write a results table.

Per model: ctx 4096 / 32768 / 131072 x KV f16 / q8_0. Every cell gets one allocation-only run.
Cells that allocate (exit 0) at 4096 and 32768 also get one fill run (prompt about 90% of ctx, 900 s cap).
128K cells are allocation only. Nothing is estimated: a cell is
  fits   = exit 0 and the log's device buffers (model+KV+compute) <= card total
  spills = exit 0 but the log's device buffers > card total (shared-memory peak and tokens/s reported)
  OOM    = non-zero exit with an out-of-memory message
  other  = anything else (shown with the exit code)
Usage: python matrix.py [model_file ...]   (defaults to the 5 below)
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
CARD_MIB = 6143
MODELS = [
    "Phi-3-mini-4k-instruct-q4.gguf",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
    "minicpm3-4b-q4_k_m.gguf",
]
OUT = LOGS / "matrix_2026-11-14.jsonl"


def run(model, ctx, kv, fill):
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "measure.py"), "--model", f"models/{model}",
           "--ctx", str(ctx), "--kv", kv, "--timeout", "900"]
    if fill:
        cmd.append("--fill")
    subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = None
    with open(LOGS / "runs.jsonl", encoding="utf-8") as f:
        for line in f:
            last = line
    return json.loads(last)


def classify(r):
    dev = ((r.get("model_buffer_mib") or {}).get("CUDA0", 0)
           + (r.get("kv_buffer_mib") or {}).get("CUDA0", 0)
           + (r.get("compute_buffer_mib") or {}).get("CUDA0", 0))
    if r.get("timed_out"):
        return "spills-unfinished", dev
    if r.get("exit_code") == 0:
        return ("spills" if dev > CARD_MIB else "fits"), dev
    return ("OOM" if r.get("oom_text_in_log") else f"other(exit {r.get('exit_code')})"), dev


def main():
    models = sys.argv[1:] or MODELS
    for m in models:
        if not (ROOT / "models" / m).exists():
            print("missing model file, skipped:", m, flush=True)
            continue
        for ctx in (4096, 32768, 131072):
            for kv in ("f16", "q8_0"):
                r = run(m, ctx, kv, False)
                status, dev = classify(r)
                rec = {"model": m, "ctx": ctx, "kv": kv, "phase": "alloc", "status": status, "device_buffers_mib": dev,
                       "shared_peak_mib": r.get("perf_peak_shared_mib"), "smi_peak_mib": r.get("peak_smi_mib"),
                       "wall_s": r.get("wall_s"), "ts": r.get("ts"), "stderr_file": r.get("stderr_file")}
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(m, ctx, kv, "alloc", status, flush=True)
                if status.startswith(("fits", "spills")) and ctx in (4096, 32768):
                    r2 = run(m, ctx, kv, True)
                    s2, dev2 = classify(r2)
                    rec2 = {"model": m, "ctx": ctx, "kv": kv, "phase": "fill", "status": s2, "device_buffers_mib": dev2,
                            "shared_peak_mib": r2.get("perf_peak_shared_mib"), "smi_peak_mib": r2.get("peak_smi_mib"),
                            "prompt_tokens": r2.get("prompt_tokens"), "prompt_tok_s": r2.get("prompt_tok_s"),
                            "gen_tok_s": r2.get("gen_tok_s"), "timed_out": r2.get("timed_out"), "wall_s": r2.get("wall_s"),
                            "ts": r2.get("ts"), "stderr_file": r2.get("stderr_file")}
                    with open(OUT, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec2) + "\n")
                    print(m, ctx, kv, "fill", s2, r2.get("prompt_tok_s"), flush=True)


if __name__ == "__main__":
    main()
