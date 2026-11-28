"""Measure peak GPU memory of llama.cpp at a given context size and KV-cache type.

One run = one `llama-completion` process. While it runs, a sidecar thread polls
`nvidia-smi` (dedicated VRAM, every 200 ms) and `typeperf` (Windows "GPU Adapter Memory"
dedicated + shared usage, every 1 s; shared usage rising means the driver spilled to system RAM).
Results are appended to logs/runs.jsonl. Nothing is estimated: a field that was not read is null.

Usage:
    python measure.py --model models/Phi-3-mini-4k-instruct-q4.gguf --ctx 4096 --kv f16 [--fill]
    --fill  also sends a prompt of roughly 90% of the context so the compute buffer is exercised.
"""
import argparse
import csv
import io
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA = ROOT / "downloads" / "llama-b12340" / "llama-completion.exe"
TOKENIZE = ROOT / "downloads" / "llama-b12340" / "llama-tokenize.exe"
LOGS = ROOT / "logs"
SAMPLE = ("The server allocates a key and value tensor for every layer and every token of every active sequence. "
          "When requests arrive the scheduler reserves memory for the weights, the cache and the activations. ")

OOM_PATTERNS = re.compile(r"out of memory|failed to allocate|cudaMalloc failed|unable to allocate|ErrorOutOfDeviceMemory", re.I)
KV_RE = re.compile(r"(CUDA\d+|CUDA_Host|CPU)\s+KV buffer size\s*=\s*([\d.]+)\s*MiB")
COMPUTE_RE = re.compile(r"(CUDA\d+|CUDA_Host|CPU)\s+compute buffer size\s*=\s*([\d.]+)\s*MiB")
MODEL_RE = re.compile(r"(CUDA\d+|CUDA_Host|CPU)\s+model buffer size\s*=\s*([\d.]+)\s*MiB", re.I)
SPEED_RE = re.compile(r"prompt eval time.*?([\d.]+) tokens per second", re.S)
EVAL_RE = re.compile(r"\beval time.*?([\d.]+) tokens per second")


def smi_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    return int(out[0]) if out and out[0].strip().isdigit() else None


class Sidecar(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.peak_smi = None
        self.samples = 0
        self.tp = None
        self.tp_peak = {}  # instance -> {"dedicated": mib, "shared": mib}

    def run(self):
        self.tp = subprocess.Popen(
            ["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage", "-si", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        reader = threading.Thread(target=self._read_tp, daemon=True)
        reader.start()
        while not self.stop.is_set():
            try:
                v = smi_used_mib()
            except Exception:
                v = None
            if v is not None:
                self.samples += 1
                self.peak_smi = v if self.peak_smi is None else max(self.peak_smi, v)
            time.sleep(0.2)
        self.tp.terminate()

    def _read_tp(self):
        header = None
        for line in self.tp.stdout:
            line = line.strip()
            if not line.startswith('"'):
                continue
            row = next(csv.reader(io.StringIO(line)))
            if header is None:
                header = row
                continue
            for name, val in zip(header[1:], row[1:]):
                m = re.search(r"GPU Adapter Memory\((.*?)\)\\(Dedicated|Shared) Usage", name)
                if not m:
                    continue
                try:
                    mib = float(val) / 1024 ** 2
                except ValueError:
                    continue
                d = self.tp_peak.setdefault(m.group(1), {"dedicated": 0.0, "shared": 0.0})
                key = m.group(2).lower()
                d[key] = max(d[key], mib)


def count_tokens(text, model):
    r = subprocess.run([str(TOKENIZE), "-m", str(model), "--stdin", "--show-count", "--no-bos"],
                       input=text, capture_output=True, text=True, timeout=120)
    m = re.search(r"Total number of tokens:\s*(\d+)", r.stdout + r.stderr)
    return int(m.group(1)) if m else None


def make_prompt(model, target_tokens):
    """Repeat SAMPLE until the tokenizer says it is close to target_tokens (never above)."""
    per = count_tokens(SAMPLE, model)
    if not per:
        return None, None
    n = max(1, target_tokens // per)
    text = SAMPLE * n
    return text, count_tokens(text, model)


def run_one(model, ctx, kv, fill, timeout_s, prompt_target=None):
    LOGS.mkdir(exist_ok=True)
    kvtype = {"f16": "f16", "q8_0": "q8_0"}[kv]
    base = smi_used_mib()
    prompt_tokens = None
    cmd = [str(LLAMA), "-m", str(model), "-c", str(ctx), "-ngl", "99", "-fa", "on", "-ctk", kvtype, "-ctv", kvtype,
           "-no-cnv", "--no-display-prompt", "--perf", "-n", "8", "-fit", "off", "-lv", "4"]
    prompt_file = None
    if fill:
        text, prompt_tokens = make_prompt(model, prompt_target or int(ctx * 0.9))
        prompt_file = LOGS / ("prompt_ctx%d%s.txt" % (ctx, ("_t%d" % prompt_target) if prompt_target else ""))
        prompt_file.write_text(text, encoding="utf-8")
        cmd += ["-f", str(prompt_file)]
    else:
        cmd += ["-p", "Hello"]
    side = Sidecar()
    side.start()
    time.sleep(2.5)  # let both samplers take a baseline sample
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
        code, err, timed_out = p.returncode, p.stderr, False
    except subprocess.TimeoutExpired as e:
        code, err, timed_out = None, (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or ""), True
    wall = time.time() - t0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    stderr_file = LOGS / ("run_%s_c%d_%s%s.stderr.txt" % (stamp, ctx, kv, "_fill" if fill else ""))
    stderr_file.write_text(err, encoding="utf-8")
    time.sleep(1.5)
    side.stop.set()
    side.join(timeout=5)

    def sums(rx):
        out = {}
        for dev, mib in rx.findall(err):
            out[dev] = out.get(dev, 0.0) + float(mib)
        return out

    nv = {k: v for k, v in side.tp_peak.items()}
    # the NVIDIA adapter is the instance with the largest dedicated peak
    gpu_inst = max(nv, key=lambda k: nv[k]["dedicated"]) if nv else None
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": Path(model).name, "ctx": ctx, "kv": kv, "fill": bool(fill), "prompt_tokens": prompt_tokens,
        "flash_attn": "on", "ngl": 99,
        "baseline_smi_mib": base, "peak_smi_mib": side.peak_smi, "smi_samples": side.samples,
        "perf_counter_gpu_instance": gpu_inst,
        "perf_peak_dedicated_mib": None if not gpu_inst else round(nv[gpu_inst]["dedicated"], 1),
        "perf_peak_shared_mib": None if not gpu_inst else round(nv[gpu_inst]["shared"], 1),
        "kv_buffer_mib": sums(KV_RE), "compute_buffer_mib": sums(COMPUTE_RE), "model_buffer_mib": sums(MODEL_RE),
        "oom_text_in_log": bool(OOM_PATTERNS.search(err)), "exit_code": code, "timed_out": timed_out, "wall_s": round(wall, 1),
        "prompt_tok_s": (SPEED_RE.findall(err) or [None])[-1], "gen_tok_s": (EVAL_RE.findall(err) or [None])[-1],
        "stderr_file": str(stderr_file.name), "fit_flag": "off",
        "stderr_tail": err.strip().splitlines()[-6:],
    }
    with open(LOGS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--kv", choices=["f16", "q8_0"], required=True)
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--prompt-tokens", type=int, default=None, help="with --fill: fixed prompt size (about this many tokens) instead of 90%% of ctx")
    a = ap.parse_args()
    rec = run_one(ROOT / a.model if not Path(a.model).is_absolute() else Path(a.model), a.ctx, a.kv, a.fill, a.timeout, a.prompt_tokens)
    print(json.dumps({k: v for k, v in rec.items() if k != "stderr_tail"}, indent=1))
    if rec["exit_code"] != 0:
        print("--- stderr tail ---")
        print("\n".join(rec["stderr_tail"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
