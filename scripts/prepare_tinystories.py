"""EX3 data: a TinyStories prefix mapped onto the Tiny Shakespeare character vocabulary.

Downloads the first ``--mb`` megabytes of TinyStories-train.txt, turns the story separators
into blank lines and drops every character the Shakespeare vocabulary lacks (curly quotes,
most digits, ...). Writes ``data/tinystories.txt`` plus a small JSON report.

    python scripts/prepare_tinystories.py --mb 250
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from nanoserve.data import CharTokenizer, shakespeare_text
from nanoserve.env import write_result

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mb", type=int, default=250)
    p.add_argument("--out", default="data/tinystories.txt")
    args = p.parse_args()
    raw_path = Path("data/tinystories_raw.txt")
    if not raw_path.exists():
        req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{args.mb * 2**20 - 1}"})
        with urllib.request.urlopen(req) as r:
            raw_path.write_bytes(r.read())
    raw = raw_path.read_bytes().decode("utf-8", errors="ignore")
    text = raw.replace("<|endoftext|>", "\n\n").replace("’", "'").replace("“", "")
    tok = CharTokenizer.from_text(shakespeare_text())
    mapped = tok.filter(text)
    Path(args.out).write_text(mapped, encoding="utf-8")
    write_result(
        "results/ex3_corpus.json",
        {
            "source": URL,
            "bytes_downloaded": raw_path.stat().st_size,
            "chars_raw": len(text),
            "chars_kept": len(mapped),
            "frac_dropped": 1 - len(mapped) / len(text),
            "shakespeare_chars": len(shakespeare_text()),
        },
    )
    print(f"kept {len(mapped):,} of {len(text):,} chars -> {args.out}")


if __name__ == "__main__":
    main()
