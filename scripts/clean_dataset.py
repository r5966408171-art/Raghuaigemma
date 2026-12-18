"""Normalize and deduplicate downloaded JSONL text into data/clean/*.txt."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ODIA_RANGE = range(0x0B00, 0x0B80)
DEVANAGARI_RANGE = range(0x0900, 0x0980)

def script_ratio(text, codepoints):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(ord(c) in codepoints for c in letters) / len(letters)

def looks_like_language(text, lang):
    if lang == "odia":
        return script_ratio(text, ODIA_RANGE) >= 0.18
    if lang == "hindi":
        return script_ratio(text, DEVANAGARI_RANGE) >= 0.18
    if lang == "english":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and sum("a" <= c.lower() <= "z" for c in letters) / len(letters) >= 0.70
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/downloaded")
    parser.add_argument("--output-dir", default="data/clean")
    parser.add_argument("--min-chars", type=int, default=80)
    args = parser.parse_args()

    src, dst = Path(args.input_dir), Path(args.output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for lang in ("odia", "hindi", "english"):
        source = src / f"{lang}.jsonl"
        if not source.exists():
            print(f"SKIP {lang}: {source} not found")
            continue
        output = dst / f"{lang}.txt"
        seen, kept, removed = set(), 0, 0
        with source.open(encoding="utf-8") as inp, output.open("w", encoding="utf-8") as out:
            for line in inp:
                try:
                    row = json.loads(line)
                    text = unicodedata.normalize("NFC", str(row.get("text", "")))
                    text = re.sub(r"\s+", " ", text).strip()
                except (json.JSONDecodeError, TypeError):
                    removed += 1
                    continue
                if len(text) < args.min_chars or not looks_like_language(text, lang):
                    removed += 1
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                if digest in seen:
                    removed += 1
                    continue
                seen.add(digest)
                out.write(text + "\n")
                kept += 1
        print(f"{lang}: kept={kept:,}, removed={removed:,}, output={output}")
    print("Cleaning complete. Inspect samples before tokenizer training.")

if __name__ == "__main__":
    main()
