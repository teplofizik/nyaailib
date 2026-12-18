#!/usr/bin/env python3
"""Builds the default psyche C files into models/psyche/ (or --out-dir)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from default_psyche import compile_default_psyche  # noqa: E402
from nya import write_c_psyche  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    default_out = TOOLS_DIR.parent / "models" / "psyche"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(default_out))
    args = parser.parse_args(argv)

    psyche = compile_default_psyche()
    header_path, source_path = write_c_psyche(psyche, args.out_dir)
    print(
        f"{psyche.name}: channels={psyche.channel_count} blocks={len(psyche.blocks)} "
        f"state={psyche.state_size} traits={len(psyche.traits)} "
        f"presets={list(psyche.presets)}"
    )
    print(f"wrote {header_path}")
    print(f"wrote {source_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
