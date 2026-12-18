"""Stream a capped sample from the configured Hugging Face datasets.

This downloads text only; it never downloads model weights. Streaming avoids
intentionally caching the full corpus. Check each upstream dataset card/license
before using the resulting corpus, especially for commercial redistribution.
"""
import argparse
import json
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/datasets.json")
    parser.add_argument("--output-dir", default="data/downloaded")
    parser.add_argument("--max-chars", type=int, default=None,
                        help="Override the per-language character cap.")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Missing optional dependency. Run: pip install 'datasets>=3.0,<5.0'")

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cap = args.max_chars or int(cfg["max_chars_per_language"])
    min_chars = int(cfg.get("min_chars_per_document", 80))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in cfg["datasets"]:
        lang = spec["language"]
        repo = spec["repo_id"]
        license_id = spec["license"].lower()
        if license_id not in {"apache-2.0", "cc-by-4.0", "cc-by-sa-4.0"}:
            raise SystemExit(f"License not in approved review list for {repo}: {license_id}")

        target = out_dir / f"{lang}.jsonl"
        chars = 0
        rows = 0
        seen = set()
        print(f"Streaming {repo} [{spec['split']}] -> {target}")
        stream = load_dataset(repo, split=spec["split"], streaming=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in stream:
                text = row.get(spec["text_field"], "")
                if not isinstance(text, str):
                    continue
                text = " ".join(text.split())
                if len(text) < min_chars:
                    continue
                key = hash(text)
                if key in seen:
                    continue
                seen.add(key)
                remaining = cap - chars
                if remaining <= 0:
                    break
                text = text[:remaining]
                if len(text) < min_chars:
                    break
                handle.write(json.dumps({"text": text, "language": lang, "source": repo,
                                         "license": license_id}, ensure_ascii=False) + "\n")
                chars += len(text)
                rows += 1
                if chars >= cap:
                    break
        print(f"  saved {rows:,} docs / {chars:,} characters")
        if rows == 0:
            print(f"  WARNING: no usable rows from {repo}; check dataset card/config/field.")

    print("Download sampling complete. Review data/raw attribution and source terms before training.")

if __name__ == "__main__":
    main()
