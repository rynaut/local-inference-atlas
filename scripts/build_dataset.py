"""Build data/models.json: KV cache bytes per token for open models, every row derived from the
model's own config.json (pinned to a commit, with a sha256 of the exact bytes).

Nothing is typed in by hand. If a config does not state enough to derive the KV cache without
guessing, the row keeps kv_bytes_per_token_fp16 = null and says why in `notes`.

Usage (Python 3.9+, standard library only):
    python tools/build_dataset.py [--list tools/models_list.json] [--out data]
Gated repos need a token in the Windows user env var HF_TOKEN (never written anywhere). Without it
they are skipped and listed in data/skipped.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

SIZES = {"4k": 4096, "32k": 32768, "128k": 131072}
LAYER_KEYS = ("num_hidden_layers", "n_layer", "num_layers")
HEAD_KEYS = ("num_attention_heads", "n_head", "num_heads")
KV_KEYS = ("num_key_value_heads", "num_kv_heads", "n_head_kv")
HIDDEN_KEYS = ("hidden_size", "n_embd", "d_model")


def _first_int(cfg, keys):
    for k in keys:
        v = cfg.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def _blank(model_type):
    return {
        "attention": None, "model_type": model_type, "layers": None, "kv_heads": None, "head_dim": None,
        "kv_lora_rank": None, "qk_rope_head_dim": None, "global_layers": None, "window": None, "attn_layers": None,
        "kv_elems_per_token": None, "kv_bytes_per_token_fp16": None,
        "full_attention_upper_bound_bytes_per_token_fp16": None, "notes": "",
    }


def normalize(raw):
    """config.json dict -> one dataset row (without provenance fields)."""
    cfg = dict(raw)
    if isinstance(raw.get("text_config"), dict):
        cfg = {**raw, **raw["text_config"]}
    model_type = cfg.get("model_type")
    row = _blank(model_type)

    layers = _first_int(cfg, LAYER_KEYS)
    if layers is None:
        row["notes"] = "layers not found in config.json"
        return row
    row["layers"] = layers

    # --- MLA: one latent + rope key per layer, no factor 2 ---
    rank, rope = cfg.get("kv_lora_rank"), cfg.get("qk_rope_head_dim")
    if isinstance(rank, int) and isinstance(rope, int) and rank > 0 and rope > 0:
        row["attention"] = "mla"
        row["kv_lora_rank"], row["qk_rope_head_dim"] = rank, rope
        row["kv_elems_per_token"] = layers * (rank + rope)
        row["kv_bytes_per_token_fp16"] = row["kv_elems_per_token"] * 2
        row["notes"] = "compressed latent cache (as in vLLM/SGLang MLA); other runtimes may cache decompressed K and V"
        return row

    heads = _first_int(cfg, HEAD_KEYS)
    kv = _first_int(cfg, KV_KEYS)
    if kv is None and cfg.get("multi_query") is True:
        kv = 1
    if kv is None:
        kv = heads  # no KV-head field: full multi-head attention
    hidden = _first_int(cfg, HIDDEN_KEYS)
    head_dim = cfg.get("head_dim") if isinstance(cfg.get("head_dim"), int) and cfg.get("head_dim") > 0 else None
    if head_dim is None and heads and hidden and hidden % heads == 0:
        head_dim = hidden // heads
    if heads is None or kv is None:
        row["notes"] = "attention heads not found in config.json"
        return row
    if head_dim is None:
        row["notes"] = "head_dim not in config.json and not derivable as hidden_size / heads"
        return row
    row["kv_heads"], row["head_dim"] = kv, head_dim
    per_layer = 2 * kv * head_dim
    kind = "mha" if kv == heads else ("mqa" if kv == 1 else "gqa")

    def unsupported(note):
        row["attention"] = None
        row["notes"] = note
        row["full_attention_upper_bound_bytes_per_token_fp16"] = layers * per_layer * 2
        return row

    layer_types = cfg.get("layer_types")
    window = cfg.get("sliding_window")
    window = window if isinstance(window, int) and window > 0 else None

    if isinstance(layer_types, list) and len(layer_types) == layers:
        full = sum(1 for t in layer_types if t == "full_attention")
        sliding = sum(1 for t in layer_types if t == "sliding_attention")
        other = layers - full - sliding
        if other > 0 and sliding > 0:
            return unsupported("layer_types mixes sliding and non-attention layers; not derived")
        if other > 0:
            row["attention"], row["attn_layers"] = "hybrid", full
            row["kv_elems_per_token"] = full * per_layer
            row["kv_bytes_per_token_fp16"] = row["kv_elems_per_token"] * 2
            row["notes"] = "only full-attention layers hold KV; recurrent/linear state is a separate fixed cost, not counted"
            return row
        if sliding > 0:
            if window is None:
                return unsupported("layer_types has sliding layers but no sliding_window value")
            row["attention"], row["global_layers"], row["window"] = "sliding", full, window
            return row
        row["attention"] = kind
        row["kv_elems_per_token"] = layers * per_layer
        row["kv_bytes_per_token_fp16"] = row["kv_elems_per_token"] * 2
        return row

    period, offset = cfg.get("attn_layer_period"), cfg.get("attn_layer_offset")
    if isinstance(period, int) and period > 0 and isinstance(offset, int):
        n_attn = sum(1 for i in range(layers) if i % period == offset)
        row["attention"], row["attn_layers"] = "hybrid", n_attn
        row["kv_elems_per_token"] = n_attn * per_layer
        row["kv_bytes_per_token_fp16"] = row["kv_elems_per_token"] * 2
        row["notes"] = "attention every attn_layer_period layers from attn_layer_offset; state-space state not counted"
        return row

    if cfg.get("use_sliding_window") is True:
        return unsupported("use_sliding_window is true but which layers use it is not stated per layer in config.json")
    if window is not None and cfg.get("use_sliding_window") is not False:
        if model_type in ("mistral", "mixtral"):
            row["attention"], row["global_layers"], row["window"] = "sliding", 0, window
            row["notes"] = "sliding_window applies to all layers for this model type"
            return row
        return unsupported("sliding_window is set but the layer pattern is not in config.json; KV not derived")

    row["attention"] = kind
    row["kv_elems_per_token"] = layers * per_layer
    row["kv_bytes_per_token_fp16"] = row["kv_elems_per_token"] * 2
    return row


def kv_bytes(row, tokens, bytes_per_elem=2):
    """KV cache bytes for one sequence of `tokens`, or None if the row is unsupported."""
    att = row.get("attention")
    if att is None:
        return None
    if att == "sliding":
        per_layer = 2 * row["kv_heads"] * row["head_dim"]
        local = row["layers"] - row["global_layers"]
        elems = per_layer * (row["global_layers"] * tokens + local * min(tokens, row["window"]))
        return int(round(elems * bytes_per_elem))
    return int(round(row["kv_elems_per_token"] * tokens * bytes_per_elem))


# ---------------------------------------------------------------- network part
def _get(url, token):
    req = urllib.request.Request(url, headers={"User-Agent": "kv-dataset-builder"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def fetch_model(repo, token):
    """Return (row or None, skip_reason or None)."""
    try:
        info = json.loads(_get("https://huggingface.co/api/models/" + repo, token))
    except urllib.error.HTTPError as e:
        return None, "model info HTTP %d" % e.code
    except Exception as e:  # network
        return None, "model info error: %s" % type(e).__name__
    sha = info.get("sha")
    if not sha:
        return None, "no commit sha in model info"
    url = "https://huggingface.co/%s/raw/%s/config.json" % (repo, sha)
    try:
        body = _get(url, token)
    except urllib.error.HTTPError as e:
        why = {401: "gated or private (no token)", 403: "gated: license not accepted for this token", 404: "no config.json"}.get(e.code, "HTTP %d" % e.code)
        return None, why
    except Exception as e:
        return None, "config error: %s" % type(e).__name__
    try:
        cfg = json.loads(body)
    except ValueError:
        return None, "config.json is not valid JSON"
    row = normalize(cfg)
    row.update({"id": repo, "config_url": url, "commit": sha, "config_sha256": hashlib.sha256(body).hexdigest(),
                "fetched_on": date.today().isoformat(), "license": (info.get("cardData") or {}).get("license")})
    for label, n in SIZES.items():
        b = kv_bytes(row, n)
        row["kv_gib_%s_fp16" % label] = None if b is None else b / 1024 ** 3
    return row, None


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=str(here / "models_list.json"))
    ap.add_argument("--out", default=str(here.parent / "data"))
    args = ap.parse_args(argv)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    repos = json.loads(Path(args.list).read_text(encoding="utf-8"))["repos"]
    rows, skipped = [], []
    for repo in repos:
        row, why = fetch_model(repo, token)
        if row is None:
            skipped.append({"id": repo, "reason": why})
        else:
            rows.append(row)
        time.sleep(0.3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": 1, "generated_on": date.today().isoformat(), "token_used": bool(token),
        "formulas": {
            "mha_gqa_mqa": "2 x layers x kv_heads x head_dim x bytes",
            "mla": "layers x (kv_lora_rank + qk_rope_head_dim) x bytes",
            "sliding": "bytes x 2 x kv_heads x head_dim x (global_layers x ctx + local_layers x min(ctx, window))",
            "hybrid": "2 x attn_layers x kv_heads x head_dim x bytes",
        },
        "models": rows,
    }
    (out / "models.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "skipped.json").write_text(json.dumps(skipped, indent=1), encoding="utf-8")
    derived = sum(1 for r in rows if r["kv_bytes_per_token_fp16"] is not None or r["attention"] == "sliding")
    print("rows: %d (KV derived: %d)  skipped: %d" % (len(rows), derived, len(skipped)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
