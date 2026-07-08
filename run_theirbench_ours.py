"""Run OUR DeepreadQA on the CAS benchmark under their per-question setting.

For each question, a temporary subset store containing exactly the
question's 2-5 gold docs is carved out of the enriched master store, and the
production 5-tool agent answers from it (answer_lang=en). This mirrors the
paper's evaluation setting where the agent sees only that question's docs.

Usage:
    python3 run_theirbench_ours.py --bench SyllabusQA \
        --master /home/juli/RLM/sciarena-papers/deepread-cas-data/ourskb/syllabusqa.db \
        --out runs/syllabusqa_ours.jsonl [--workers 4]
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import sqlite3
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, "/home/juli/CAE-QA/DeepreadQA")
from deepread_sdk import Reader  # noqa: E402
from deepreadqa.config import Config  # noqa: E402
from deepreadqa.harness import DeepreadQA  # noqa: E402
from deepreadqa.retrieval import SearchIndex  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_theirbench_ours")

DATA_ROOT = Path("/home/juli/RLM/sciarena-papers/deepread-cas-data")


def local_doc_ids(raw) -> list[str]:
    paths = ast.literal_eval(raw) if isinstance(raw, str) else raw
    return [Path(p).name for p in paths]


def subset_store(master: str, doc_ids: list[str], dst: str) -> None:
    con = sqlite3.connect(dst)
    try:
        con.execute("ATTACH DATABASE ? AS m", (master,))
        con.execute("CREATE TABLE documents AS SELECT * FROM m.documents WHERE doc_id IN (%s)"
                    % ",".join("?" * len(doc_ids)), doc_ids)
        con.execute("CREATE TABLE sections AS SELECT * FROM m.sections WHERE doc_id IN (%s)"
                    % ",".join("?" * len(doc_ids)), doc_ids)
        con.execute("CREATE TABLE meta AS SELECT * FROM m.meta")
        con.execute("UPDATE meta SET value=? WHERE key='n_docs'", (str(len(doc_ids)),))
        con.commit()
        n = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if n != len(doc_ids):
            raise RuntimeError(f"subset store has {n}/{len(doc_ids)} docs")
    finally:
        con.close()


def main() -> None:
    load_dotenv("/home/juli/CAE-QA/DeepreadQA/.env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=["SyllabusQA", "QASPER"])
    ap.add_argument("--master", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rich_path = Path(args.out).with_suffix(".rich.jsonl")

    rows = [json.loads(l) for l in
            open(DATA_ROOT / args.bench / "DeepRead-synthetic-qa.jsonl", encoding="utf-8")]
    items = [{"item_idx": i, "question": r["q"],
              "doc_ids": local_doc_ids(r["md_paths"])} for i, r in enumerate(rows)]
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

    lock = threading.Lock()
    tmp_root = tempfile.mkdtemp(prefix="ours_subset_")

    def answer_one(it: dict) -> tuple[int, dict]:
        idx = it["item_idx"]
        db = os.path.join(tmp_root, f"q{idx:03d}.db")
        if not os.path.exists(db):
            subset_store(args.master, it["doc_ids"], db)
        cfg = Config.from_env(db_path=db, answer_lang="en")
        reader = Reader(db)
        qa = DeepreadQA(cfg, reader=reader, index=SearchIndex(reader))
        res = qa.answer(it["question"])
        rich = {"item_idx": idx, "question": it["question"], "answer": res.answer,
                "iterations": res.iterations, "total_tokens": res.total_tokens,
                "forced_final": res.forced_final, "error": res.error,
                "seen_docs": sorted(res.seen_docs), "tool_calls": res.tool_calls}
        return idx, rich

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(answer_one, it): it for it in todo}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                idx, rich = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.error("item %s crashed: %s", it["item_idx"], str(exc)[:300])
                idx = it["item_idx"]
                rich = {"item_idx": idx, "question": it["question"], "answer": "",
                        "error": str(exc)[:300]}
            with lock:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"item_idx": idx, "answer": rich.get("answer", "")},
                                        ensure_ascii=False) + "\n")
                with rich_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rich, ensure_ascii=False) + "\n")
            logger.info("item %d done (%d chars)", idx, len(rich.get("answer", "")))
    logger.info("all done -> %s", args.out)


if __name__ == "__main__":
    main()
