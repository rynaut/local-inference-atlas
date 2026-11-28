"""Predicted vs measured fit table for one VRAM size.  Usage:  python fit_table.py --vram 6144 [--md]

Prediction (weights + KV cache only; the compute buffer is NOT modelled, it is listed from the measurement):
    weights_mib = GGUF file size in MiB
    kv_mib      = KV bytes per token at fp16 (from the model's config.json, data/models.json) x context / 2^20
                  q8_0 KV = 34 bytes per 32 values vs 64 for f16, so x 34/64
    verdict     = "fits" if weights + kv <= vram else "exceeds"   (a prediction cannot tell spills from OOM)
Measured status comes from data/measurements.jsonl (matrix-6gb-2026-11-14): fits / spills / OOM.
A prediction agrees when "fits" meets fits, or "exceeds" meets spills or OOM.
Where the config gives no KV figure the prediction is left blank. Phi-3-mini uses the full-attention upper bound and is labelled as such.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Q8_RATIO = 34 / 64


def kv_mib(bytes_per_token_fp16, ctx, kv):
    return bytes_per_token_fp16 * ctx / 1024 ** 2 * (Q8_RATIO if kv == "q8_0" else 1.0)


def predict(weights_mib, kv_mib_value, vram_mib):
    return "fits" if weights_mib + kv_mib_value <= vram_mib else "exceeds"


def agrees(predicted, measured):
    if predicted == "fits":
        return measured == "fits"
    if predicted == "exceeds":
        return measured in ("spills", "OOM")
    return None


def table_rows(rows, models_by_id, vram):
    out = []
    for r in rows:
        m = models_by_id.get(r["model_id"]) or {}
        bpt = m.get("kv_bytes_per_token_fp16")
        basis = "config.json"
        if bpt is None and m.get("full_attention_upper_bound_bytes_per_token_fp16") is not None:
            bpt, basis = m["full_attention_upper_bound_bytes_per_token_fp16"], "full-attention upper bound"
        rec = {"model": r.get("model_label", r["model_id"]), "ctx": r["ctx"], "kv": r["kv"], "measured": r["status"],
               "predicted": None, "kv_pred_mib": None, "kv_meas_mib": r.get("kv_buffer_mib"), "weights_mib": r.get("gguf_file_mib"),
               "compute_meas_mib": r.get("compute_buffer_mib"), "agrees": None, "basis": basis if bpt is not None else ""}
        if bpt is not None and r.get("gguf_file_mib") is not None:
            k = kv_mib(bpt, r["ctx"], r["kv"])
            rec["kv_pred_mib"] = round(k, 1)
            rec["predicted"] = predict(r["gguf_file_mib"], k, vram)
            rec["agrees"] = agrees(rec["predicted"], r["status"])
        out.append(rec)
    return out


def load(root=ROOT):
    models = {m["id"]: m for m in json.loads((root / "data" / "models.json").read_text(encoding="utf-8"))["models"]}
    rows = [json.loads(l) for l in (root / "data" / "measurements.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return models, [r for r in rows if r["experiment"] == "matrix-6gb-2026-11-14"]


def fmt(x):
    return "" if x is None else (("%.1f" % x) if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram", type=int, required=True, help="VRAM in MiB to predict for (6144 = the measured card)")
    ap.add_argument("--md", action="store_true", help="print a Markdown table")
    a = ap.parse_args()
    models, rows = load()
    t = table_rows(rows, models, a.vram)
    cols = ["model", "ctx", "kv", "weights_mib", "kv_pred_mib", "kv_meas_mib", "compute_meas_mib", "predicted", "measured", "agrees", "basis"]
    sep = " | " if a.md else "\t"
    if a.md:
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    else:
        print(sep.join(cols))
    for r in t:
        line = sep.join(fmt(r[c]) for c in cols)
        print(("| " + line + " |") if a.md else line)
    scored = [r for r in t if r["agrees"] is not None]
    print("\nvram=%d MiB | cells %d | predicted %d | agree %d | disagree %d | blank (no KV figure) %d"
          % (a.vram, len(t), len(scored), sum(r["agrees"] for r in scored), sum(not r["agrees"] for r in scored), len(t) - len(scored)))
    if a.vram != 6144:
        print("note: measured statuses are for the 6144 MiB card only; at another VRAM size the comparison is not a test.")


if __name__ == "__main__":
    main()
