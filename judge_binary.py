"""Binary LLM-as-judge in the DeepRead paper's protocol (its Fig. 6 style):
judge semantic equivalence of a model answer against the golden answer, with
flexible numeric matching. One verdict per item; reports accuracy.

Applied IDENTICALLY to every system under comparison. The paper used
DeepSeek V3.2 (temp 0); that model has no channel here, so the default judge
is deepseek-v4-flash (nearest family) — pass --judge-model to vary.

Usage:
    python3 judge_binary.py --gold gold.json --predictions preds.jsonl \
        --out verdicts.json [--judge-model deepseek/deepseek-v4-flash]
gold: JSON list with item_idx/question/answer (golden). predictions: JSONL
{item_idx, answer}.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("judge_binary")

_SYSTEM = (
    "You are an impartial grader. Decide whether the MODEL ANSWER is correct "
    "with respect to the GOLDEN ANSWER for the given question.\n"
    "- Judge semantic equivalence, not wording; the model answer may contain "
    "extra correct context.\n"
    "- Numbers: allow flexible matching (rounding, units spelled differently, "
    "percentages vs ratios) as long as the value is the same.\n"
    "- If the golden answer has multiple required parts, ALL parts must be "
    "covered correctly.\n"
    '- Reply with JSON only: {"correct": true/false, "reason": "<one sentence>"}'
)


def _extract_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                value, _ = decoder.raw_decode(text[i:])
                if isinstance(value, dict):
                    return value
            except ValueError:
                continue
    raise ValueError(f"no JSON object in judge reply ({text[:80]!r})")


def judge_one(client: OpenAI, models: list[str], q: str, gold: str,
              pred: str) -> dict:
    """Try each judge model in order; None verdict when all fail."""
    user = f"QUESTION:\n{q}\n\nGOLDEN ANSWER:\n{gold}\n\nMODEL ANSWER:\n{pred}"
    last: Exception | None = None
    for model in models:
        for _ in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model, temperature=0.0, max_tokens=900,
                    messages=[{"role": "system", "content": _SYSTEM},
                              {"role": "user", "content": user}])
                text = resp.choices[0].message.content or ""
                if not text.strip():
                    raise ValueError("empty judge reply")
                verdict = _extract_json(text)
                return {"correct": bool(verdict.get("correct")),
                        "reason": str(verdict.get("reason", ""))[:300],
                        "judged_by": model}
            except Exception as exc:  # noqa: BLE001
                last = exc
    logger.error("judge undecided after all models: %s", str(last)[:160])
    return {"correct": None, "reason": f"judge_error: {str(last)[:160]}",
            "judged_by": None}


def main() -> None:
    load_dotenv("/home/juli/CAE-QA/DeepreadQA/.env")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-model", default="deepseek/deepseek-v4-flash")
    ap.add_argument("--fallback-judge", default="glm-5.2")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    gold = {g["item_idx"]: g for g in json.loads(Path(args.gold).read_text(encoding="utf-8"))}
    preds = {}
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            preds[r["item_idx"]] = r["answer"]
    missing = sorted(set(gold) - set(preds))
    if missing:
        logger.warning("%d items missing predictions (count as wrong): %s",
                       len(missing), missing[:6])

    client = OpenAI(base_url=os.environ.get("AIBERM_BASE_URL", "https://aiberm.com/v1"),
                    api_key=os.environ["AIBERM_API_KEY"], timeout=120.0)
    results: dict[int, dict] = {}
    lock = threading.Lock()

    models = [args.judge_model] + ([args.fallback_judge] if args.fallback_judge else [])

    def work(idx: int) -> None:
        g = gold[idx]
        pred = preds.get(idx, "")
        if not pred.strip():
            v = {"correct": False, "reason": "empty prediction", "judged_by": None}
        else:
            v = judge_one(client, models, g["question"], g["answer"], pred)
        with lock:
            results[idx] = v

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(work, i) for i in gold]
        for f in as_completed(futs):
            f.result()

    decided = {k: v for k, v in results.items() if v["correct"] is not None}
    n_correct = sum(1 for v in decided.values() if v["correct"])
    acc = n_correct / len(decided) if decided else 0.0
    report = {"accuracy": round(acc, 4), "n": len(gold),
              "n_decided": len(decided), "n_correct": n_correct,
              "n_undecided": len(gold) - len(decided),
              "judge_model": args.judge_model,
              "fallback_judge": args.fallback_judge,
              "verdicts": {str(k): results[k] for k in sorted(results)}}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    logger.info("accuracy=%.4f (%d/%d decided, %d undecided) -> %s", acc,
                n_correct, len(decided), report["n_undecided"], args.out)


if __name__ == "__main__":
    main()
