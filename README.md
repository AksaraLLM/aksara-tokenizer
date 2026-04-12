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

```python
from aksara_tokenizer import AksaraTokenizer

# Load tokenizer
tokenizer = AksaraTokenizer.from_pretrained("AksaraLLM/aksara-tokenizer-v1")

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
# Clone the repository
git clone https://github.com/aksaraLLM/aksara-tokenizer.git
cd aksara-tokenizer

# Install dependencies
pip install -e ".[dev]"

# Train tokenizer from data
python -m aksara_tokenizer.train \
  --data-dir data/tokenizer_training/ \
  --vocab-size 65536 \
  --output tokenizer_v1/

# Run fertility benchmarks
python -m aksara_tokenizer.benchmark \
  --tokenizer tokenizer_v1/ \
  --compare gpt4,llama2,mistral
```

## Project Structure

```
aksara-tokenizer/
├── aksara_tokenizer/
│   ├── __init__.py
│   ├── tokenizer.py           # Main tokenizer class
│   ├── train.py               # Tokenizer training
│   ├── benchmark.py           # Fertility benchmarking
│   └── utils.py               # Utilities
├── data/
│   └── tokenizer_training/    # Training data samples
├── tokenizer_v1/              # Trained tokenizer files
├── configs/
│   └── tokenizer_config.yaml  # Training configuration
├── tests/
├── LICENSE
├── README.md
└── pyproject.toml
```

## Contributing

We especially need help with:
- 🌍 **Training data** for underrepresented languages
- 📊 **Fertility analysis** across different language families
- 🔤 **Special token design** for chat, code, math formats

See [CONTRIBUTING.md](https://github.com/aksaraLLM/community/blob/main/CONTRIBUTING.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
