"""T109: llama-server prompt caching, cache_prompt on vs off (20 Nov 2026).

Same fixed prompt (3,401 tokens for Phi-3-mini, from logs/prompt_ctx4096_t3500.txt), -c 4096, q8_0 KV, flash attention on, -fit off.
Per rep: start a fresh server, send the SAME prompt twice (request 1 = cold, request 2 = warm), n=5 reps per arm, arms interleaved.
Records TTFT (first streamed chunk), llama-server timings (prompt_n, cache_n, prompt tok/s) and peak VRAM (nvidia-smi). Nothing estimated.
Output: logs/cache_prompt_2026-11-20.jsonl (one row per request).
"""
import json, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "downloads" / "llama-b12340" / "llama-server.exe"
MODEL = ROOT / "models" / "Phi-3-mini-4k-instruct-q4.gguf"
PROMPT = ROOT / "logs" / "prompt_ctx4096_t3500.txt"
OUT = ROOT / "logs" / "cache_prompt_2026-11-20.jsonl"
PORT = 8089


def parse_timings(final):
    t = (final or {}).get("timings") or {}
    return {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"),
            "prompt_tok_s": t.get("prompt_per_second"), "gen_n": t.get("predicted_n"), "gen_tok_s": t.get("predicted_per_second")}


def summarize(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}


def plan(n):
    return [(arm, i + 1) for i in range(n) for arm in ("on", "off")]


def battery_blocks(status):
    """Win32_Battery BatteryStatus: 2 = AC. Anything else (or unknown) blocks the run."""
    return status != 2


def battery_status():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                       capture_output=True, text=True, timeout=30).stdout.strip()
    return int(r) if r.isdigit() else None


def request(prompt, cache, timeout=900):
    body = json.dumps({"prompt": prompt, "n_predict": 8, "stream": True, "cache_prompt": cache, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % PORT, body, {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; final = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:])
            if ttft is None and d.get("content"):
                ttft = time.time() - t0
            final = d
    return ttft, time.time() - t0, final


def wait_ready(proc, limit=240):
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            if urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3).status == 200:
                return True
        except Exception:
            time.sleep(2)
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sys.path.insert(0, str(ROOT))
    import measure
    prompt = PROMPT.read_text(encoding="utf-8")
    for arm, rep in plan(n):
        if battery_blocks(battery_status()):
            print("ABORT: not on AC power"); return 2
        cache = arm == "on"
        side = measure.Sidecar(); side.start(); time.sleep(2.5)
        log = open(ROOT / "logs" / ("cache_server_%s_%d.stderr.txt" % (arm, rep)), "w", encoding="utf-8")
        proc = subprocess.Popen([str(SERVER), "-m", str(MODEL), "-c", "4096", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                                 "-fit", "off", "-np", "1", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
        try:
            if not wait_ready(proc):
                print("server not ready", arm, rep, flush=True); continue
            for reqno in (1, 2):
                try:
                    ttft, wall, final = request(prompt, cache)
                    err = None
                except Exception as e:
                    ttft = wall = final = None; err = repr(e)
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arm": arm, "rep": rep, "req": reqno, "cache_prompt": cache,
                       "ttft_s": None if ttft is None else round(ttft, 3), "wall_s": None if wall is None else round(wall, 2),
                       "peak_smi_mib": side.peak_smi, "prompt_tokens": 3401, "ctx": 4096, "kv": "q8_0", "error": err, **parse_timings(final)}
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(arm, rep, reqno, row["ttft_s"], row["prompt_n"], row["cache_n"], row["prompt_tok_s"], flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=30)
            except Exception: proc.kill()
            side.stop.set(); side.join(timeout=5); log.close(); time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
