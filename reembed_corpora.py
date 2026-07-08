"""Re-embed extracted CAS corpora with an available embedding model.

Their shipped *_emb.npy were built with Qwen/Qwen3-Embedding-8B, which has no
channel on our endpoint — query-side embeddings must live in the same space,
so document vectors are rebuilt in place with the substitute model (the
pristine originals remain inside dataset_spec.bin). vector_store paths are
rewritten to the local files.

Usage:
    python3 reembed_corpora.py --root <dir with */*_corpus.json> \
        [--model openai/text-embedding-3-small]
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from index.embedding import build_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("reembed")


def main() -> None:
    load_dotenv("/home/juli/CAE-QA/DeepreadQA/.env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", default="openai/text-embedding-3-small")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    corpus_files = sorted(glob.glob(os.path.join(args.root, "**", "*_corpus.json"),
                                    recursive=True))
    logger.info("re-embedding %d corpora with %s", len(corpus_files), args.model)
    done = failed = 0
    for cf in corpus_files:
        path = Path(cf)
        basename = path.name.removesuffix("_corpus.json")
        marker = path.parent / f"{basename}_emb.model"
        if marker.exists() and marker.read_text().strip() == args.model:
            done += 1
            continue
        try:
            corpus = json.loads(path.read_text(encoding="utf-8"))
            corpus = build_embeddings(
                corpus, output_dir=path.parent, basename=basename,
                embedding_model=args.model, embedding_batch_size=args.batch_size,
                embed_base_url=os.environ.get("AIBERM_BASE_URL", "https://aiberm.com/v1"),
                embed_api_key=os.environ["AIBERM_API_KEY"])
            path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
            marker.write_text(args.model)
            done += 1
            logger.info("[%d/%d] %s", done, len(corpus_files), basename)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.error("%s failed: %s", basename, str(exc)[:200])
    logger.info("re-embed finished: %d ok, %d failed", done, failed)


if __name__ == "__main__":
    main()
