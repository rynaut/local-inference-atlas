"""Spill control for E1 (14 Nov 2026): same ~3,500-token prompt, Phi-3-mini q8_0, -c 4096 vs -c 32768, 3 runs each, interleaved."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
out = ROOT / "logs" / "control_2026-11-14.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for i in range(START, START + N):
    for ctx in (4096, 32768):
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "measure.py"), "--model", "models/Phi-3-mini-4k-instruct-q4.gguf",
                        "--ctx", str(ctx), "--kv", "q8_0", "--fill", "--prompt-tokens", "3500", "--timeout", "900"],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        last = [l for l in open(ROOT / "logs" / "runs.jsonl", encoding="utf-8")][-1]
        r = json.loads(last); r["control_run"] = i + 1
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(i + 1, ctx, r["exit_code"], r["prompt_tokens"], r["prompt_tok_s"], r["gen_tok_s"], r["perf_peak_shared_mib"], r["wall_s"], flush=True)
