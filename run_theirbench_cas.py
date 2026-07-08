"""Run the CAS DeepRead agent on its own benchmark (per-question doc sets).

Each question in DeepRead-synthetic-qa.jsonl carries md_paths (2-5 docs);
the agent gets exactly those corpora, matching the paper's evaluation
setting. Repo-default semantic configuration; answers judged later with the
binary protocol.

Usage:
    python3 run_theirbench_cas.py --bench SyllabusQA \
        --out runs/syllabusqa_cas.jsonl [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import ast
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
logger = logging.getLogger("run_theirbench_cas")

DATA_ROOT = Path("/home/juli/RLM/sciarena-papers/deepread-cas-data")


def local_md_paths(raw) -> list[Path]:
    paths = ast.literal_eval(raw) if isinstance(raw, str) else raw
    return [DATA_ROOT / p.split("/data/")[-1] for p in paths]


def main() -> None:
    load_dotenv("/home/juli/CAE-QA/DeepreadQA/.env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=["SyllabusQA", "QASPER"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--model", default="anthropic/claude-opus-4.8")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=50)
    args = ap.parse_args()
    log_dir = Path(args.log_dir or f"runs/{args.bench.lower()}_cas_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in
            open(DATA_ROOT / args.bench / "DeepRead-synthetic-qa.jsonl", encoding="utf-8")]
    items = []
    for idx, r in enumerate(rows):
        corpora = [str(p.parent / (p.stem + "_corpus.json"))
                   for p in local_md_paths(r["md_paths"])]
        for c in corpora:
            assert Path(c).exists(), c
        items.append({"item_idx": idx, "question": r["q"], "corpora": corpora})
    if args.limit:
        items = items[: args.limit]

    done: set[int] = set()
    out_path = Path(args.out)
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("answer"):
                    done.add(rec["item_idx"])
    todo = [it for it in items if it["item_idx"] not in done]
    logger.info("%d questions todo (%d done)", len(todo), len(done))

    api_key = os.environ["AIBERM_API_KEY"]
    base_url = os.environ.get("AIBERM_BASE_URL", "https://aiberm.com/v1")
    lock = threading.Lock()

    def answer_one(it: dict) -> tuple[int, str]:
        idx = it["item_idx"]
        doc_index = load_corpus(it["corpora"], neighbor_window=None)
        qlog = JsonlLogger(str(log_dir / f"item_{idx:03d}.jsonl"))
        ans = run_agent(
            model=args.model, base_url=base_url, doc_index=doc_index,
            user_question=it["question"], logger=qlog,
            max_rounds=args.max_rounds, temperature=None, api_key=api_key,
            enable_semantic=True,
            embed_api_key=api_key, embed_base_url=base_url,
            embedding_model="openai/text-embedding-3-small",
            semantic_topk2=2,
        )
        return idx, ans or ""

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(answer_one, it): it for it in todo}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                idx, ans = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.error("item %s crashed: %s", it["item_idx"], str(exc)[:300])
                idx, ans = it["item_idx"], ""
            with lock, out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"item_idx": idx, "answer": ans},
                                    ensure_ascii=False) + "\n")
            logger.info("item %d done (%d chars)", idx, len(ans))
    logger.info("all done -> %s", args.out)


if __name__ == "__main__":
    main()
