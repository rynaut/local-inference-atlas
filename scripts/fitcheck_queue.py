r"""Fit Check, predicted stage only (T117a, 20 Nov 2026). Usage:
    python -X utf8 scripts/fitcheck_queue.py --calibrate --models-dir D:\...\kv-measure\models     (once: bits per weight from our own GGUF files)
    python -X utf8 scripts/fitcheck_queue.py [--cap 25]                                            (new models -> fitcheck/queue/)
Reads only the public Hugging Face model list and each model's config.json at a pinned commit. No weights are downloaded and nothing is measured:
every record says stage "predicted-only" and measured null. Weights are an ESTIMATE (parameters x bits per weight); the compute buffer is not modelled.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_PARAMS = 14_000_000_000
DAYS = 7
BORDER = 0.10
MIN_DOWNLOADS = 1000   # 'top downloads only': a new official model must already be downloaded at least this often
VRAMS = (6144, 8192, 12288, 24576)
CTXS = (("4k", 4096), ("32k", 32768))
# T129 (21 Nov 2026): official makers only (the 10 named by the owner plus 3 makers already in the table).
OFFICIAL_MAKERS = frozenset({"Qwen", "meta-llama", "google", "openai", "deepseek-ai", "zai-org", "ibm-granite", "microsoft",
                             "mistralai", "moonshotai", "allenai", "nvidia", "HuggingFaceTB"})
SKIP_NAME_HINTS = ("draft", "-spec", "lora", "gguf", "gptq", "awq", "adapter", "-mlx", "exl2")
CALIB_REPOS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "meta-llama/Llama-3.1-8B-Instruct": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "allenai/OLMoE-1B-7B-0924-Instruct": "olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
    "openbmb/MiniCPM3-4B": "minicpm3-4b-q4_k_m.gguf",
}


def slug(repo):
    return repo.replace("/", "__")


def _parse_ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def select_candidates(models, now, days=DAYS, max_params=MAX_PARAMS, cap=25, makers=OFFICIAL_MAKERS, min_downloads=0):
    """Recent, small enough, from an official maker (makers=None switches that filter off), ranked by downloads, top `cap`."""
    out = []
    for m in models:
        total = (m.get("safetensors") or {}).get("total")
        if not total or total > max_params or not m.get("sha") or m.get("gated"):
            continue
        if makers is not None and m["id"].split("/")[0] not in makers:
            continue
        if any(h in m["id"].lower() for h in SKIP_NAME_HINTS):
            continue
        if (m.get("downloads") or 0) < min_downloads:
            continue
        if now - _parse_ts(m["createdAt"]) > timedelta(days=days):
            continue
        out.append(m)
    out.sort(key=lambda m: (m.get("downloads") or 0, m.get("likes") or 0), reverse=True)
    return out[:cap]


def weights_mib(params, bpw):
    return params * bpw / 8 / 1024 ** 2


def verdict(weights, kv, vram):
    """fits / borderline / exceeds; None when there is no KV figure. Borderline = weights + KV within 10% of the card either side
    (our rule, not measured: it stands in for the unmodelled compute buffer and the weight estimate's error)."""
    if kv is None:
        return None
    total = weights + kv
    if total > vram * (1 + BORDER):
        return "exceeds"
    if total >= vram * (1 - BORDER):
        return "borderline"
    return "fits"


def build_record(m, cfg, cfg_sha256, bpw, now):
    row = bd.normalize(cfg)
    bpt, basis = row.get("kv_bytes_per_token_fp16"), "config.json"
    if bpt is None and row.get("full_attention_upper_bound_bytes_per_token_fp16") is not None:
        bpt, basis = row["full_attention_upper_bound_bytes_per_token_fp16"], "full-attention upper bound"
    params = m["safetensors"]["total"]
    w = weights_mib(params, bpw)
    verdicts = {}
    for vram in VRAMS:
        cell = {}
        for label, ctx in CTXS:
            for kv, ratio in (("f16", 1.0), ("q8_0", 34 / 64)):
                k = None if bpt is None else bpt * ctx / 1024 ** 2 * ratio
                cell["%s_%s" % (label, kv)] = verdict(w, k, vram)
        verdicts[str(vram)] = cell
    return {
        "stage": "predicted-only", "model_id": m["id"], "commit": m["sha"], "config_sha256": cfg_sha256,
        "created_at": m["createdAt"], "checked_at": now.isoformat(timespec="seconds"), "downloads": m.get("downloads"), "likes": m.get("likes"),
        "params": params, "attention": row.get("attention"), "kv_bytes_per_token_fp16": bpt, "kv_basis": basis if bpt is not None else "",
        "weights_mib_estimate": round(w, 1),
        "weights_basis": "estimate: params x %.2f bits per weight (our Q4_K_M files, data/bpw_calibration.json); not a measured file size" % bpw,
        "verdicts": verdicts, "note": row.get("notes") or "", "measured": None,
        "limits": "Compute buffer not modelled. Verdict compares weights + KV with the card; the runtime may differ from the config (see MiniCPM3 in docs/fit_table_6gb.md).",
    }


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "rynaut-fitcheck/0.1 (+https://rynaut.github.io)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_models(makers=OFFICIAL_MAKERS, per_maker=60):
    """Newest models per official maker (one API call each) instead of the global trending list."""
    rows = []
    for author in sorted(makers):
        q = urllib.parse.urlencode([("author", author), ("sort", "createdAt"), ("direction", "-1"), ("limit", str(per_maker)),
                                    ("expand[]", "safetensors"), ("expand[]", "createdAt"), ("expand[]", "downloads"),
                                    ("expand[]", "likes"), ("expand[]", "gated"), ("expand[]", "sha")])
        rows += json.loads(_get("https://huggingface.co/api/models?" + q))
        time.sleep(0.3)
    return rows


def calibrate(models_dir):
    vals = {}
    for repo, gguf in CALIB_REPOS.items():
        info = json.loads(_get("https://huggingface.co/api/models/%s?expand[]=safetensors" % repo))
        params = (info.get("safetensors") or {}).get("total")
        size = (Path(models_dir) / gguf).stat().st_size
        vals[repo] = {"gguf": gguf, "file_bytes": size, "params": params, "bits_per_weight": round(size * 8 / params, 3) if params else None}
    median = round(statistics.median([v["bits_per_weight"] for v in vals.values() if v["bits_per_weight"]]), 2)
    out = {"calibrated_on": datetime.now(timezone.utc).date().isoformat(), "median_bits_per_weight": median, "files": vals,
           "note": "bits per weight = GGUF file bytes x 8 / safetensors parameter count, over the Q4_K_M files whose repo lists a parameter count (%d of %d); a measured median here, not a general constant; the 1.5B file is higher (embeddings are a bigger share)" % (sum(1 for v in vals.values() if v["bits_per_weight"]), len(vals))}
    (ROOT / "data" / "bpw_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("median bits per weight", median, json.dumps({k: v["bits_per_weight"] for k, v in vals.items()}))


def run(cap, days=DAYS, min_downloads=MIN_DOWNLOADS):
    bpw = json.loads((ROOT / "data" / "bpw_calibration.json").read_text(encoding="utf-8"))["median_bits_per_weight"]
    now = datetime.now(timezone.utc)
    cands = select_candidates(list_models(), now, days=days, cap=cap, min_downloads=min_downloads)
    qdir = ROOT / "fitcheck" / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    for m in cands:
        url = "https://huggingface.co/%s/raw/%s/config.json" % (m["id"], m["sha"])
        try:
            body = _get(url)
            cfg = json.loads(body)
        except (urllib.error.URLError, ValueError) as e:
            skipped.append((m["id"], type(e).__name__))
            continue
        rec = build_record(m, cfg, hashlib.sha256(body).hexdigest(), bpw, now)
        (qdir / (slug(m["id"]) + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        done.append(rec)
        time.sleep(0.3)
    head = ("Generated %s UTC by `scripts/fitcheck_queue.py`. New models of the last %d days from official makers, at most %.0fB parameters, "
            "ranked by downloads, top %d. Weights are an estimate at %.2f bits per weight; the compute buffer is not modelled; "
            "nothing here was downloaded or measured. Parameter counts come from the repo's safetensors metadata: packed or quantized repos can under-count "
            "(a model named 9B listing 2.4B is such a case), so check the name before trusting a fits." % (now.strftime("%Y-%m-%d %H:%M"), days, MAX_PARAMS / 1e9, cap, bpw))
    lines = ["# Fit Check queue (predicted only)", "", head, "",
             "Verdict at 4K and 32K context with q8_0 KV. borderline = within 10% of the card.", "",
             "| Model | Params (B) | KV bytes/token (fp16) | 6 GB 4K | 6 GB 32K | 8 GB 32K | 12 GB 32K | 24 GB 32K | Commit |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in done:
        v = r["verdicts"]

        def g(vram, c):
            return v[str(vram)][c] or ""

        kvb = r["kv_bytes_per_token_fp16"] if r["kv_bytes_per_token_fp16"] is not None else ""
        lines.append("| %s | %.2f | %s | %s | %s | %s | %s | %s | %s |" % (
            r["model_id"], r["params"] / 1e9, kvb, g(6144, "4k_q8_0"), g(6144, "32k_q8_0"), g(8192, "32k_q8_0"),
            g(12288, "32k_q8_0"), g(24576, "32k_q8_0"), r["commit"][:10]))
    if skipped:
        lines += ["", "Skipped (config.json not readable): " + ", ".join("%s (%s)" % s for s in skipped)]
    (qdir / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("queue: %d records, %d skipped, from %d candidates" % (len(done), len(skipped), len(cands)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--models-dir")
    ap.add_argument("--cap", type=int, default=25)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--min-downloads", type=int, default=MIN_DOWNLOADS)
    a = ap.parse_args()
    if a.calibrate:
        calibrate(a.models_dir)
    else:
        run(a.cap, a.days, a.min_downloads)


if __name__ == "__main__":
    main()
