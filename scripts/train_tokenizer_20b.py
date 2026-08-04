#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  AksaraLLM 20B — TOKENIZER TRAINER (131 072 vocab, BPE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Trains a fresh byte-level BPE tokenizer on the Indonesian pretraining
corpus. The vocabulary is pinned at **131 072** tokens so the embedding
table can be powers-of-two friendly on TPU.

The vocabulary reserves a block of **special tokens** that match the
AksaraLLM chat template:

    [BOS], [EOS], [PAD], [UNK], [SYS], [/SYS], [INST], [/INST], [THINK], [/THINK]

Inputs can be any of:

  * One or more JSONL files whose records have a ``"text"`` field.
  * A directory — every ``.jsonl`` file inside is used.

Output is saved with
:meth:`aksarallm.tokenizer_utils.AksaraTokenizer.save_pretrained`, so the
resulting ``tokenizer.json`` + ``tokenizer_config.json`` drop straight into
``train_20b_{pretrain,sft,dpo}.py`` and ``inference.py``.

Optionally uploads to HF (private) via ``--upload Ezekiel999/aksara-tokenizer-20b``.

Run (full training):
    python3 scripts/train_tokenizer_20b.py \\
        --input /data/corpus_20b/cleaned/ \\
        --out  ./aksara-tokenizer-20b \\
        --vocab-size 131072

Dry-run (1 k synthetic sentences, ~2 s, CPU):
    python3 scripts/train_tokenizer_20b.py --dry-run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from typing import Iterable, Iterator

# Log lines use Unicode arrows; Windows consoles default to a legacy codepage
# (cp1252) that can't encode them, which crashes the print. Force UTF-8 so the
# script behaves the same on Windows as it does on the Linux/Colab/TPU hosts
# it's normally run on.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# The tokenizer wrapper lives inside the aksaraLLM repo. During Devin dev we
# run out of a monorepo-like /home/ubuntu/repos layout so we add the sibling
# path; a normal pip-install of ``aksarallm`` would make this unnecessary.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
SIBLING = os.path.abspath(os.path.join(REPO_ROOT, "..", "aksaraLLM"))
for p in (SIBLING,):
    if p not in sys.path:
        sys.path.insert(0, p)

from aksarallm.tokenizer_utils import AksaraTokenizer  # noqa: E402


def log(msg: str, level: str = "INFO") -> None:
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


def iter_text(paths: list[str]) -> Iterator[str]:
    for p in paths:
        if os.path.isdir(p):
            for sub in sorted(glob.glob(os.path.join(p, "**/*.jsonl"),
                                        recursive=True)):
                yield from _iter_jsonl(sub)
        else:
            yield from _iter_jsonl(p)


def _iter_jsonl(path: str) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text") or rec.get("content")
            if isinstance(text, str) and text:
                yield text


def train(paths: list[str], vocab_size: int, min_frequency: int,
          out_dir: str) -> AksaraTokenizer:
    log(f"training BPE: vocab_size={vocab_size} min_frequency={min_frequency}")
    tok = AksaraTokenizer.train_bpe_from_iterator(
        iter_text(paths),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )
    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    log(f"saved tokenizer → {out_dir} (vocab_size={tok.vocab_size})")
    return tok


def upload(out_dir: str, repo_id: str) -> int:
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        log("HF_TOKEN is not set; skipping upload.", level="WARN")
        return 0
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=True,
                        exist_ok=True)
        api.upload_folder(folder_path=out_dir, repo_id=repo_id, repo_type="model")
        log(f"uploaded tokenizer to https://huggingface.co/{repo_id}")
        return 0
    except Exception as e:
        log(f"upload failed: {e}", level="ERROR")
        return 2


# ══════════════════════════════════════════════════════════════════
#  Dry-run
# ══════════════════════════════════════════════════════════════════
_DRY_CORPUS = [
    "Indonesia adalah negara kepulauan terbesar di dunia.",
    "Jakarta adalah ibu kota Republik Indonesia.",
    "Bahasa Indonesia merupakan bahasa resmi negara ini.",
    "Pancasila adalah dasar negara Indonesia.",
    "Candi Borobudur terletak di Magelang, Jawa Tengah.",
    "Saya adalah AksaraLLM, asisten AI berbahasa Indonesia.",
]


def _dry_run(out_dir: str) -> int:
    # 1000 sentences = 6 seed sentences * ~170 repeats
    seed = _DRY_CORPUS * 170
    tok = AksaraTokenizer.train_bpe_from_iterator(
        iter(seed), vocab_size=512, min_frequency=1
    )
    tok.save_pretrained(out_dir)
    ids = tok.encode("Halo saya AksaraLLM.")
    assert isinstance(ids, list) and len(ids) > 0
    # Validate special tokens survived round-trip.
    reloaded = AksaraTokenizer.from_pretrained(out_dir)
    for t in ("[BOS]", "[EOS]", "[PAD]", "[UNK]", "[SYS]", "[/SYS]",
              "[INST]", "[/INST]", "[THINK]", "[/THINK]"):
        tid = reloaded.tokenizer.token_to_id(t)  # type: ignore[attr-defined]
        assert tid is not None, f"{t} missing after reload"
    log(f"[dry-run] vocab_size={tok.vocab_size} sample_ids_len={len(ids)}")
    log("[dry-run] OK")
    return 0


# ══════════════════════════════════════════════════════════════════
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the AksaraLLM 20B BPE tokenizer")
    ap.add_argument("--input", nargs="*", default=[],
                    help="JSONL file(s) or directory of .jsonl files.")
    ap.add_argument("--out", default="./aksara-tokenizer-20b")
    ap.add_argument("--vocab-size", type=int, default=131_072)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--upload", default=None,
                    help="HF repo id to upload to after training (e.g. Ezekiel999/aksara-tokenizer-20b).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        return _dry_run(args.out)

    if not args.input:
        ap.error("--input is required unless --dry-run.")
    train(args.input, args.vocab_size, args.min_frequency, args.out)
    if args.upload:
        return upload(args.out, args.upload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
