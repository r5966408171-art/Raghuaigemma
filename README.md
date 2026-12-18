# RaghuGPT-1 (from-scratch)

A small decoder-only Transformer language model initialized with random weights and trained on your own text. It does **not** load Gemma, Llama, or another pretrained checkpoint.

## Target architecture
- About 9.6M parameters (tied token embeddings; actual count printed at startup)
- Vocabulary target: 16,000; context: 512
- 6 Transformer blocks, width 288, 6 attention heads, FFN width 864
- Intended languages: Odia + Hindi + English (quality depends entirely on the corpus)

## Setup (Codespaces / Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data
Add UTF-8 `.txt` or `.jsonl` files under `data/raw/`.
JSONL supports `text`, or `instruction` + `output`, or `prompt` + `completion`.
Use only data you have permission to use; remove private information.
The included tiny sample is only for pipeline smoke-testing and cannot teach the model language.

## Train from random initialization
```bash
python -m raghugpt.tokenizer --input-dir data/raw --output artifacts/tokenizer.json
python -m raghugpt.prepare_data --input-dir data/raw --tokenizer artifacts/tokenizer.json --output-dir artifacts/data
python -m raghugpt.train --config configs/10m.json --max-steps 20
```
After confirming the pipeline, add a large, clean multilingual corpus and increase training steps. Checkpoints are stored in `checkpoints/`.

## Generate
```bash
python -m raghugpt.generate --checkpoint checkpoints/latest.pt --tokenizer artifacts/tokenizer.json --prompt "ନମସ୍କାର"
```

## Reality check
The weights are randomly initialized. This is genuine from-scratch training, but a 10M model trained on a tiny sample will produce poor or meaningless text. A useful language model needs a much larger, diverse, licensed corpus and substantial compute. Four CPU cores are suitable for learning and smoke tests, not fast large-scale pretraining.
