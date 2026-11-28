# Fit Check queue (predicted only)

Generated 2026-11-21 04:50 UTC by `scripts/fitcheck_queue.py`. New models of the last 30 days from official makers, at most 14B parameters, ranked by downloads, top 25. Weights are an estimate at 4.90 bits per weight; the compute buffer is not modelled; nothing here was downloaded or measured. Parameter counts come from the repo's safetensors metadata: packed or quantized repos can under-count (a model named 9B listing 2.4B is such a case), so check the name before trusting a fits.

Verdict at 4K and 32K context with q8_0 KV. borderline = within 10% of the card.

| Model | Params (B) | KV bytes/token (fp16) | 6 GB 4K | 6 GB 32K | 8 GB 32K | 12 GB 32K | 24 GB 32K | Commit |
|---|---|---|---|---|---|---|---|---|
| microsoft/Mage-VL-Cowork | 4.74 | 147456 | fits | fits | fits | fits | fits | 6fbe7f91da |
| microsoft/Aion-1.0-Instruct-2.3B | 2.29 |  |  |  |  |  |  | 28902cbfd9 |
