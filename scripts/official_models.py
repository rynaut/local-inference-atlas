r"""T129 (21 Nov 2026): add the newest official releases to data/models.json with a release date, and build the table data.
Usage:
    python -X utf8 scripts/official_models.py --fetch        add/refresh the RELEASES below (config.json at a pinned commit; reads HF_TOKEN from the environment, never prints it)
    python -X utf8 scripts/official_models.py --table PATH   write the table payload (data.json) from data/models.json, data/measurements.jsonl, data/table_params.json
`released_on` = the date the repository was created on Hugging Face (the API's createdAt), not a vendor announcement date.
"""
import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd  # noqa: E402
from fitcheck_queue import OFFICIAL_MAKERS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NEW_DAYS = 90
MOE_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")

# Newest official releases per maker, picked from each maker's Hugging Face listing on 21 Nov 2026 (flagship + one small where one exists).
RELEASES = [
    "Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-0.8B",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct", "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "google/gemma-4-31B-it", "google/gemma-4-12B-it", "google/gemma-4-E4B-it",
    "openai/gpt-oss-20b", "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4-Pro-0813",
    "zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash",
    "ibm-granite/granite-switch-4.1-8b", "ibm-granite/granite-4.1-8b", "ibm-granite/granite-4.1-3b",
    "microsoft/Phi-4-mini-instruct",
    "mistralai/Mistral-Large-4-1T-A52B", "mistralai/Mistral-Medium-3.5-128B",
    "moonshotai/Kimi-K3.1-Pro", "moonshotai/Kimi-K3",
]


def is_moe(cfg):
    return any(isinstance(cfg.get(k), int) and not isinstance(cfg.get(k), bool) and cfg[k] > 1 for k in MOE_KEYS)


def clean_row(row):
    """A derived KV size of 0 bytes is not a measurement of anything: leave it blank and say why."""
    if row.get("kv_bytes_per_token_fp16") == 0:
        row["kv_bytes_per_token_fp16"] = None
        row["notes"] = ((row.get("notes") or "") + " derived KV size was 0 bytes per token (no cached attention layers found in config.json); left blank").strip()
    return row


def release_date(created_at):
    return created_at[:10] if created_at else None


def is_new(released_on, now, days=NEW_DAYS):
    if not released_on:
        return False
    d = date.fromisoformat(released_on)
    age = (now.date() - d).days
    return 0 <= age <= days


def merge(old, new):
    """Existing rows stay; new ids are appended; a release date fills a blank but never replaces a value."""
    by_id = {r["id"]: r for r in old}
    out = list(old)
    for r in new:
        if r["id"] in by_id:
            cur = by_id[r["id"]]
            for k, v in r.items():
                if cur.get(k) in (None, "") and v not in (None, ""):
                    cur[k] = v
        else:
            out.append(r)
            by_id[r["id"]] = r
    return out


def table_row(r, now):
    rel = r.get("released_on")
    return {
        "id": r["id"], "fam": r["id"].split("/")[0], "att": r.get("attention"), "b": r.get("kv_bytes_per_token_fp16"),
        "p": r.get("params_b"), "win": r.get("window"), "notes": r.get("notes") or "", "url": r.get("config_url"),
        "lic": r.get("license"), "moe": bool(r.get("moe")), "rel": rel, "new": is_new(rel, now),
        "off": r["id"].split("/")[0] in OFFICIAL_MAKERS,
    }


def _api(repo, token):
    import urllib.request
    req = urllib.request.Request("https://huggingface.co/api/models/" + repo, headers={"User-Agent": "rynaut-atlas/0.1"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def fetch_release(repo, token):
    row, why = bd.fetch_model(repo, token)
    if row is None:
        return None, why
    info = _api(repo, token)
    row["released_on"] = release_date(info.get("createdAt"))
    total = (info.get("safetensors") or {}).get("total")
    row["params_b"] = round(total / 1e9, 2) if total else None
    try:
        import urllib.request
        body = urllib.request.urlopen(urllib.request.Request(row["config_url"], headers={"Authorization": "Bearer " + token} if token else {}), timeout=60).read()
        c = json.loads(body)
        c = {**c, **c["text_config"]} if isinstance(c.get("text_config"), dict) else c
        row["moe"] = is_moe(c)
    except Exception:
        row["moe"] = None
    clean_row(row)
    row["official"] = True
    row["released_on_basis"] = "Hugging Face repository created date"
    return row, None


def do_fetch():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    path = ROOT / "data" / "models.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    new, skipped = [], []
    for repo in RELEASES:
        row, why = fetch_release(repo, token)
        (skipped if row is None else new).append({"id": repo, "reason": why} if row is None else row)
        time.sleep(0.3)
    # backfill dates and params for the existing rows
    for r in doc["models"]:
        if not r.get("released_on"):
            try:
                info = _api(r["id"], token)
                r["released_on"] = release_date(info.get("createdAt"))
                r["released_on_basis"] = "Hugging Face repository created date"
            except Exception:
                r["released_on"] = None
            time.sleep(0.2)
    doc["models"] = merge(doc["models"], new)
    doc["schema"] = 2
    doc["generated_on"] = date.today().isoformat()
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (ROOT / "data" / "official_skipped.json").write_text(json.dumps(skipped, indent=1), encoding="utf-8")
    print("models now %d | added %d | skipped %d %s" % (len(doc["models"]), len(new), len(skipped), [s["id"] + ": " + str(s["reason"]) for s in skipped]))


def build_table(out_path, now=None):
    now = now or datetime.now(timezone.utc)
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    params = json.loads((ROOT / "data" / "table_params.json").read_text(encoding="utf-8"))   # params (B) of the original 70, carried over from the live table
    for r in models:
        if r.get("params_b") is None and r["id"] in params:
            r["params_b"] = params[r["id"]]["p"]
            r["moe"] = r.get("moe") if r.get("moe") is not None else params[r["id"]].get("moe")
    rows = [table_row(r, now) for r in models]
    rows = [r for r in rows if r["p"] is not None]
    meas = {}
    for line in (ROOT / "data" / "measurements.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        if m["experiment"] != "matrix-6gb-2026-11-14":
            continue
        meas.setdefault(m["model_id"], {})["%d_%s" % (m["ctx"], m["kv"])] = [m["status"], round(m["device_buffers_mib"])]
    files = json.loads((ROOT / "data" / "table_params.json").read_text(encoding="utf-8")).get("_files", {})
    from build_measurements import HARDWARE, RUNTIME  # noqa: E402
    payload = {"rows": rows, "measured": meas, "files": files, "hw": "NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6,143 MiB usable, driver 581.95, Windows 11, 5,154 MiB free before any load",
               "rt": "llama.cpp b12340, Windows CUDA 12.4 build, flash attention on, -ngl 99, -fit off", "built_on": now.date().isoformat(), "new_days": NEW_DAYS}
    Path(out_path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--table")
    a = ap.parse_args()
    if a.fetch:
        do_fetch()
    if a.table:
        p = build_table(a.table)
        print("table rows %d, new %d" % (len(p["rows"]), sum(r["new"] for r in p["rows"])))


if __name__ == "__main__":
    main()
