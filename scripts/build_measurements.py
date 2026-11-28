r"""Build data/measurements.jsonl from the raw run logs. Usage:
    python -X utf8 scripts/build_measurements.py --logs D:\...\kv-measure\logs --models-dir D:\...\kv-measure\models
Nothing is estimated. Speeds are summarised as n / median / min / max over the runs that produced them; a cell with no run has n 0 and blanks.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_stats import summarize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = "llama.cpp b12340 (Windows, CUDA 12.4 build), flash attention on, -ngl 99, -fit off"
HARDWARE = ("NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB, 5154 MiB free before any load), driver 581.95, "
            "Windows 11, Intel Core i5-13450HX, CUDA sysmem fallback at driver default")
MODEL_IDS = {
    "Phi-3-mini-4k-instruct-q4.gguf": ("microsoft/Phi-3-mini-4k-instruct", "Phi-3-mini-4k (MHA)"),
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct (GQA)"),
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf": ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct (GQA)"),
    "olmoe-1b-7b-0924-instruct-q4_k_m.gguf": ("allenai/OLMoE-1B-7B-0924", "OLMoE-1B-7B-Instruct (MoE)"),
    "minicpm3-4b-q4_k_m.gguf": ("openbmb/MiniCPM3-4B", "MiniCPM3-4B (MLA)"),
}
BUF = {k: re.compile(r"(CUDA\d+|CUDA_Host|CPU)\s+%s buffer size\s*=\s*([\d.]+)\s*MiB" % k) for k in ("KV", "compute", "model")}


def buffers(stderr_path):
    """CUDA0 buffer sizes (MiB) from a llama.cpp log; None when the log has no such line."""
    out = {"kv": None, "compute": None, "model": None}
    try:
        text = Path(stderr_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for k, key in (("KV", "kv"), ("compute", "compute"), ("model", "model")):
        vals = [float(mib) for dev, mib in BUF[k].findall(text) if dev == "CUDA0"]
        out[key] = round(sum(vals), 2) if vals else None
    return out


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def matrix_rows(logs, models_dir):
    rows = read_jsonl(logs / "matrix_2026-11-14.jsonl")
    fills = {(r["model"], r["ctx"], r["kv"]): r for r in rows if r["phase"] == "fill"}
    out = []
    for r in rows:
        if r["phase"] != "alloc":
            continue
        key = (r["model"], r["ctx"], r["kv"])
        f = fills.get(key)
        mid, label = MODEL_IDS[r["model"]]
        b = buffers(logs / r["stderr_file"])
        gguf = Path(models_dir) / r["model"]
        out.append({
            "experiment": "matrix-6gb-2026-11-14", "model_id": mid, "model_label": label, "gguf": r["model"],
            "gguf_file_mib": round(gguf.stat().st_size / 1024 ** 2, 2) if gguf.exists() else None,
            "ctx": r["ctx"], "kv": r["kv"], "status": r["status"],
            "device_buffers_mib": r["device_buffers_mib"], "model_buffer_mib": b["model"], "kv_buffer_mib": b["kv"],
            "compute_buffer_mib": b["compute"], "shared_peak_mib": r["shared_peak_mib"],
            "fill_status": f["status"] if f else None, "prompt_tokens": f.get("prompt_tokens") if f else None,
            "prompt_tok_s": summarize([f.get("prompt_tok_s")] if f else []),
            "gen_tok_s": summarize([f.get("gen_tok_s")] if f else []),
            "runtime": RUNTIME, "hardware": HARDWARE,
            "source": "kv-measure/logs/matrix_2026-11-14.jsonl; %s%s" % (r["stderr_file"], "; " + f["stderr_file"] if f else ""),
        })
    return out


def control_rows(logs):
    rows = read_jsonl(logs / "control_2026-11-14.jsonl")
    out = []
    for ctx in sorted({r["ctx"] for r in rows}):
        rr = [r for r in rows if r["ctx"] == ctx]
        out.append({
            "experiment": "control-spill-2026-11-14", "model_id": MODEL_IDS[rr[0]["model"]][0], "model_label": MODEL_IDS[rr[0]["model"]][1],
            "ctx": ctx, "kv": "q8_0", "prompt_tokens": rr[0]["prompt_tokens"],
            "prompt_tok_s": summarize([r["prompt_tok_s"] for r in rr]), "gen_tok_s": summarize([r["gen_tok_s"] for r in rr]),
            "shared_peak_mib": summarize([r["perf_peak_shared_mib"] for r in rr]), "wall_s": summarize([r["wall_s"] for r in rr]),
            "runtime": RUNTIME, "hardware": HARDWARE,
            "source": "kv-measure/logs/control_2026-11-14.jsonl (same %d-token prompt, runs interleaved)" % rr[0]["prompt_tokens"],
        })
    return out


def cache_rows(logs):
    p = logs / "cache_prompt_2026-11-20.jsonl"
    if not p.exists():
        return []
    rows = [r for r in read_jsonl(p) if not r.get("error")]
    out = []
    for cache in (True, False):
        for req in (1, 2):
            rr = [r for r in rows if r["cache_prompt"] == cache and r["req"] == req]
            out.append({
                "experiment": "cache-prompt-2026-11-20", "model_id": "microsoft/Phi-3-mini-4k-instruct", "model_label": "Phi-3-mini-4k (MHA)",
                "ctx": 4096, "kv": "q8_0", "cache_prompt": cache, "request": req, "prompt_tokens": 3401,
                "ttft_s": summarize([r["ttft_s"] for r in rr]), "prompt_n": summarize([r["prompt_n"] for r in rr]),
                "cache_n": summarize([r["cache_n"] for r in rr]), "peak_smi_mib": summarize([r["peak_smi_mib"] for r in rr]),
                "runtime": RUNTIME.replace("llama.cpp b12340", "llama.cpp b12340 llama-server, -np 1"), "hardware": HARDWARE,
                "source": "kv-measure/logs/cache_prompt_2026-11-20.jsonl (fresh server per rep; request 2 repeats request 1)",
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "measurements.jsonl"))
    a = ap.parse_args()
    logs = Path(a.logs)
    rows = matrix_rows(logs, a.models_dir) + control_rows(logs) + cache_rows(logs)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("wrote %d rows to %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
