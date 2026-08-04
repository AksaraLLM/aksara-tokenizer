# 🔤 aksara-tokenizer

**Custom multilingual tokenizer for AksaraLLM — optimized for Indonesian & Southeast Asian languages.**

<p align="center">
  <a href="https://github.com/aksaraLLM/aksara-tokenizer/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://discord.gg/aksarallm"><img src="https://img.shields.io/badge/Discord-Join-7289da?logo=discord" alt="Discord"></a>
  <a href="https://huggingface.co/aksaraLLM"><img src="https://img.shields.io/badge/🤗-Tokenizer-yellow" alt="HuggingFace"></a>
</p>

---

## Overview

Standard tokenizers (GPT, LLaMA, etc.) are heavily biased toward English, requiring significantly more tokens to represent Indonesian and other Southeast Asian languages — making inference slower and more expensive.

**aksara-tokenizer** is trained on a multilingual corpus with **intentional oversampling of underrepresented languages** to achieve better fertility rates (fewer tokens per word) across target languages.

## Why a Custom Tokenizer?

| Tokenizer | "Selamat pagi" (Good morning) | Tokens |
|-----------|-------------------------------|--------|
| GPT-4 | `Sel` `amat` ` pagi` | 3 |
| LLaMA-2 | `Se` `lam` `at` ` p` `agi` | 5 |
| **AksaraLLM** | `Selamat` ` pagi` | 2 ✅ |

Better tokenization = faster inference + cheaper training + better model quality for target languages.

## Features

- 🔤 **BPE tokenizer** trained with SentencePiece / HuggingFace Tokenizers
- 🌏 **Multilingual optimization** for ID, EN, JV, SU, MS, TH, VI, TL, and more
- 📊 **64K-128K vocab size** balancing coverage and embedding efficiency
- 🧮 **Code-aware** — proper handling of programming languages
- 📐 **Math-aware** — digit splitting and math symbol handling
- ⚡ **Fast** — Rust-backed tokenization via HuggingFace Tokenizers

## Quick Start

The actual tokenizer implementation currently lives in the `aksaraLLM` repo as
`aksarallm.tokenizer_utils.AksaraTokenizer` (a thin wrapper around HuggingFace's
`tokenizers` library) — this repo trains it via `scripts/train_tokenizer_20b.py`.
Clone `aksaraLLM` as a sibling directory (or `pip install` it) to use it:

```python
import sys
sys.path.insert(0, "../aksaraLLM")  # not needed once aksarallm is pip-installable

from aksarallm.tokenizer_utils import AksaraTokenizer

# Load tokenizer
tokenizer = AksaraTokenizer.from_pretrained("./aksara-tokenizer-20b")

# Encode text
tokens = tokenizer.encode("Halo, apa kabar? Saya sedang belajar AI.")
print(f"Tokens: {tokens}")
print(f"Token count: {len(tokens)}")

# Decode tokens
text = tokenizer.decode(tokens)
print(f"Decoded: {text}")

# Fertility rate analysis
tokenizer.fertility_report("Sample Indonesian text here...")
```

### Training a Tokenizer

```bash
# Clone the repositories side by side
git clone https://github.com/AksaraLLM/aksara-tokenizer.git
git clone https://github.com/AksaraLLM/aksaraLLM.git
cd aksara-tokenizer

# Install dependencies (tokenizers only — no torch required)
pip install tokenizers huggingface_hub

# Dry-run (sanity check, ~2s on CPU)
python3 scripts/train_tokenizer_20b.py --dry-run

# Full training run
python3 scripts/train_tokenizer_20b.py \
  --input /data/corpus_20b/cleaned/ \
  --out ./aksara-tokenizer-20b \
  --vocab-size 131072
```

## Project Structure

```
aksara-tokenizer/
├── scripts/
│   └── train_tokenizer_20b.py  # Trainer CLI (uses aksarallm.tokenizer_utils)
├── LICENSE
└── README.md
```

The `aksara_tokenizer/` standalone package (dedicated `tokenizer.py`,
`benchmark.py`, `train.py`, `pyproject.toml`, `tests/`) described in earlier
drafts of this README hasn't been built yet — it's a natural next step once
the wrapper in `aksarallm.tokenizer_utils` stabilizes, so it can be
`pip install`-ed independently of the rest of the `aksaraLLM` repo.

## Contributing

We especially need help with:
- 🌍 **Training data** for underrepresented languages
- 📊 **Fertility analysis** across different language families
- 🔤 **Special token design** for chat, code, math formats

See [CONTRIBUTING.md](https://github.com/aksaraLLM/community/blob/main/CONTRIBUTING.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
