# Changelog

## 0.2.0 (draft, 21 Nov 2026; not yet public)
- `data/models.json`: 88 models. Added 18 newest official releases (Qwen, Google Gemma, DeepSeek, Zhipu GLM, IBM Granite, Microsoft Phi-4-mini, Mistral, Moonshot Kimi; OpenAI gpt-oss already present) with `released_on` (Hugging Face repository created date, also backfilled for the original 70), parameter counts and the `moe` flag. Config at a pinned commit as before. Skipped: Meta Llama 4 (gated, licence not accepted for this token). Rows whose config gives no usable KV figure stay blank (Gemma 4, DeepSeek V4, Phi-4-mini, GLM-5.3-Flash); a derived 0 bytes per token is blanked with a note. Mistral-Large-4 has no parameter count on Hugging Face and is left out of the table payload.
- `scripts/official_models.py`: `--fetch` adds the releases, `--table` writes the payload for the Model Fit Table (`NEW` = released in the last 90 days).
- `scripts/fitcheck_queue.py`: official makers only, ranked by downloads, minimum 1,000 downloads, per-maker listing instead of the global trending list.

## 0.1.0 (draft, 20 Nov 2026; not yet public)
- `data/models.json`: KV-cache cost per token for 70 open models, derived from each model's `config.json` at a pinned commit (commit and sha256 per row; 9 rows left blank where the config does not say which layers hold a KV cache).
- `data/measurements.jsonl`: 36 rows from one RTX 3050 6 GB laptop GPU, llama.cpp b12340:
  - 30 cells of the 5-model matrix (13 to 15 Nov 2026): 14 fit, 5 spill, 11 out of memory;
  - the same-prompt spill control (5 runs per window, 14 Nov);
  - the prompt-cache test (`cache_prompt` on vs off, n = 5 per arm, 20 Nov).
- `scripts/fit_table.py --vram 6144`: predicted vs measured (27 of 30 cells agree; the 3 that do not are MiniCPM3-4B, MLA).
- `scripts/build_measurements.py`: rebuilds the measurements from the raw run logs. `scripts/reproduce/`: the measurement scripts as run.
- `fitcheck/queue/`: predicted-only fit verdicts for newly published models (no weights downloaded, nothing measured).
