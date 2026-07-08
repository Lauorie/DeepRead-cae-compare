"""Batch-run the CAS DeepRead agent over CAE-MultiDoc (120 questions).

Loads all 143 gold-pool corpora once (doc_id = 1-based position in sorted
filename order, mapping saved for traceability), then answers each question
with the repo-default "semantic" configuration (bm25 + regex + semantic +
read_section tools, semantic_topk2=2, max_rounds=50, temperature omitted for
the aiberm anthropic channel). Resumable via the predictions file.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from agent.logger import JsonlLogger
from agent.runner import run_agent
from tool.corpus import load_corpus

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_cae_multidoc")

EVAL_FILE = "/home/juli/CAE-QA/CAE-MultiDoc/data/CAE-MultiDoc-eval.json"


def main() -> None:
    load_dotenv("/home/juli/CAE-QA/DeepreadQA/.env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus-dir", default="cas_corpus")
    ap.add_argument("--out", default="runs/cas_md143.jsonl")
    ap.add_argument("--log-dir", default="runs/logs")
    ap.add_argument("--model", default="anthropic/claude-opus-4.8")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=50)
    args = ap.parse_args()

    corpus_files = sorted(glob.glob(os.path.join(args.corpus_dir, "*_corpus.json")))
    assert len(corpus_files) == 143, f"expected 143 corpora, got {len(corpus_files)}"
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mapping = {i + 1: os.path.basename(p) for i, p in enumerate(corpus_files)}
    Path(args.out + ".docmap.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")

    doc_index = load_corpus(corpus_files, neighbor_window=None)
    logger.info("loaded %d corpora", len(corpus_files))

    questions = json.loads(Path(EVAL_FILE).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]
    done: set[int] = set()
    out_path = Path(args.out)
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("answer"):
                    done.add(rec["item_idx"])
    todo = [q for q in questions if q["item_idx"] not in done]
    logger.info("%d questions todo (%d done)", len(todo), len(done))

    api_key = os.environ["AIBERM_API_KEY"]
    base_url = os.environ.get("AIBERM_BASE_URL", "https://aiberm.com/v1")
    lock = threading.Lock()

    def answer_one(q: dict) -> tuple[int, str]:
        idx = q["item_idx"]
        qlog = JsonlLogger(os.path.join(args.log_dir, f"item_{idx:03d}.jsonl"))
        ans = run_agent(
            model=args.model, base_url=base_url, doc_index=doc_index,
            user_question=q["question"], logger=qlog,
            max_rounds=args.max_rounds, temperature=None, api_key=api_key,
            enable_semantic=True,
            embed_api_key=api_key, embed_base_url=base_url,
            embedding_model="openai/text-embedding-3-small",
            semantic_topk2=2,
        )
        return idx, ans or ""

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(answer_one, q): q for q in todo}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                idx, ans = fut.result()
            except Exception as exc:  # noqa: BLE001 - one bad item must not abort
                logger.error("item %s crashed: %s", q["item_idx"], str(exc)[:300])
                idx, ans = q["item_idx"], ""
            with lock, out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"item_idx": idx, "answer": ans},
                                    ensure_ascii=False) + "\n")
            logger.info("item %d done (%d chars)", idx, len(ans))
    logger.info("all done -> %s", args.out)


if __name__ == "__main__":
    main()
