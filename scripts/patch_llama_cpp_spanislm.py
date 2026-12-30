#!/usr/bin/env python3
"""Apply idempotent llama.cpp conversion patches for spanislm-16k-baseline models.

Fixes three upstream conversion blockers encountered when exporting CervantesLabs
Minigolfo checkpoints (`GPTNeoX` baseline and `Glm4Moe` #97) to GGUF:
1. `conversion/base.py`: register the `spanislm-16k-baseline` ByteLevel BPE
   pre-tokenizer checksum (`ff652a93...`) as `"gpt-2"`.
2. `conversion/glm.py`: fall back from `_set_vocab_glm()` to `_set_vocab_gpt2()`
   when custom BPE tokenizers do not include `[gMASK]`.
3. `conversion/gptneox.py`: emit `output.weight` when `tie_word_embeddings=True`
   so `gptneox.cpp` loads tied checkpoints cleanly.

Usage:
  python scripts/patch_llama_cpp_spanislm.py --llama-dir /path/to/llama.cpp
  python scripts/patch_llama_cpp_spanislm.py --llama-dir /path/to/llama.cpp --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPANISLM_CHKHSH = "ff652a93b173e4387f89f2a2681b1bf89f1ce4ba7b7247ada30b4ecd9a558259"


def _patch_file(path: Path, marker: str, target: str, replacement: str, check_only: bool,
                old_marker: str | None = None) -> str:
    if not path.is_file():
        return f"MISSING: {path}"
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return f"OK (already patched): {path.name}"
    # An earlier version of this patch is present: `target` would then match another class further down.
    if old_marker is not None and old_marker in text:
        return f"OLD_PATCH: {path} (revert this file and re-run)"
    if target not in text:
        return f"UNEXPECTED_CONTEXT: {path} (upstream layout changed)"
    if check_only:
        return f"NEEDS_PATCH: {path.name}"
    path.write_text(text.replace(target, replacement, 1), encoding="utf-8")
    return f"PATCHED: {path.name}"


def apply_patches(llama_dir: Path, check_only: bool = False) -> list[str]:
    conv_dir = llama_dir / "conversion"
    results = []

    # 1. spanislm-16k-baseline pre-tokenizer checksum -> gpt-2
    results.append(
        _patch_file(
            conv_dir / "base.py",
            marker=SPANISLM_CHKHSH,
            target='        if res is None:\n            logger.warning("\\n")',
            replacement=(
                f'        if chkhsh == "{SPANISLM_CHKHSH}":\n'
                '            # spanislm-16k-baseline (ByteLevel GPT-2 regex)\n'
                '            res = "gpt-2"\n\n'
                '        if res is None:\n'
                '            logger.warning("\\n")'
            ),
            check_only=check_only,
        )
    )

    # 2. Glm4Moe custom GPT-2 BPE fallback when [gMASK] is absent
    results.append(
        _patch_file(
            conv_dir / "glm.py",
            marker='if "[gMASK]" in tokenizer.get_added_vocab():',
            old_marker="except KeyError:\n            return self._set_vocab_gpt2()",
            target="    def set_vocab(self):\n        return self._set_vocab_glm()",
            replacement=(
                "    def set_vocab(self):\n"
                "        from transformers import AutoTokenizer\n"
                "        tokenizer = AutoTokenizer.from_pretrained(self.dir_model)\n"
                '        if "[gMASK]" in tokenizer.get_added_vocab():\n'
                "            return self._set_vocab_glm()\n"
                "        return self._set_vocab_gpt2()"
            ),
            check_only=check_only,
        )
    )

    # 3. GPTNeoX tied embeddings output.weight emission
    results.append(
        _patch_file(
            conv_dir / "gptneox.py",
            marker='yield ("output.weight", data_torch)',
            target="        yield from super().modify_tensors(data_torch, name, bid)",
            replacement=(
                "        yield from super().modify_tensors(data_torch, name, bid)\n"
                "        # tie_word_embeddings emit output.weight\n"
                '        if name == "gpt_neox.embed_in.weight" and self.hparams.get("tie_word_embeddings", False):\n'
                '            yield ("output.weight", data_torch)'
            ),
            check_only=check_only,
        )
    )

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-dir", type=Path, required=True, help="Path to llama.cpp checkout")
    ap.add_argument("--check", action="store_true", help="Check patch status without modifying files")
    args = ap.parse_args()

    results = apply_patches(args.llama_dir, check_only=args.check)
    for line in results:
        print(line)
    if any(r.startswith(("MISSING:", "UNEXPECTED_CONTEXT:", "NEEDS_PATCH:", "OLD_PATCH:")) for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
