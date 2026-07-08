"""Head-to-head analysis: CAS DeepRead vs our DeepreadQA on CAE-MultiDoc-143.

Reads both eval reports (same rubrics + anchors + judge) and both trajectory
logs, prints a markdown comparison: scores, buckets, tool behavior, cost.
"""
from __future__ import annotations

import glob
import json
import statistics
from collections import Counter
from pathlib import Path

MD = "/home/juli/CAE-QA/DeepreadQA/runs/multidoc"
CAS_LOGS = "/home/juli/CAE-QA/deepread-cas/runs/logs"
SEARCH_TOOLS = {"bm25_search", "semantic_retrieval", "regex_search",
                "vector_search", "hybrid_search"}


def eval_stats(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    per = {r["item_idx"]: (r.get("score") or 0.0) for r in d["per_candidate"]}
    a = d["aggregate"]
    return {
        "mean": a["mean_score"], "anchored": a["mean_anchored"],
        "per": per,
        "high": sum(1 for s in per.values() if s >= 0.85),
        "low": sum(1 for s in per.values() if s <= 0.5),
    }


def cas_trajectories() -> dict:
    out = {}
    for f in sorted(glob.glob(f"{CAS_LOGS}/item_*.jsonl")):
        idx = int(Path(f).stem.split("_")[1])
        rounds = 0
        tools: list[str] = []
        tokens = 0
        for line in open(f, encoding="utf-8"):
            ev = json.loads(line)
            e = ev.get("event")
            if e == "llm_request":
                rounds += 1
            elif e == "tool_call":
                tools.append(ev.get("tool") or "?")
            elif e == "llm_http_success":
                usage = ev.get("usage") or {}
                tokens += int(usage.get("total_tokens") or 0)
        out[idx] = {"rounds": rounds, "tools": tools, "tokens": tokens}
    return out


def ours_trajectories() -> dict:
    out = {}
    for f in sorted(glob.glob(f"{MD}/md143_s*.rich.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            out[r["item_idx"]] = {
                "rounds": r["iterations"],
                "tools": [t["tool"] for t in r["tool_calls"]],
                "tokens": r["total_tokens"],
            }
    return out


def behavior(trajs: dict, read_name: str) -> dict:
    n = len(trajs)
    s2r = sum(1 for t in trajs.values()
              if t["tools"] and t["tools"][0] in SEARCH_TOOLS | {"search"}
              and any(x == read_name for x in t["tools"][1:]))
    s_calls = sum(1 for t in trajs.values() for x in t["tools"]
                  if x in SEARCH_TOOLS | {"search", "grep"})
    r_calls = sum(1 for t in trajs.values() for x in t["tools"] if x == read_name)
    hist = Counter(x for t in trajs.values() for x in t["tools"])
    return {
        "s2r": s2r / n if n else 0.0,
        "cs_cr": (s_calls / r_calls) if r_calls else float("inf"),
        "rounds": statistics.mean(t["rounds"] for t in trajs.values()),
        "calls": statistics.mean(len(t["tools"]) for t in trajs.values()),
        "tokens": statistics.mean(t["tokens"] for t in trajs.values()),
        "hist": dict(hist.most_common()),
    }


def main() -> None:
    ours = eval_stats(f"{MD}/md143.eval.json")
    cas = eval_stats(f"{MD}/cas_md143.eval.json")
    to, tc = ours_trajectories(), cas_trajectories()
    bo, bc = behavior(to, "read_section"), behavior(tc, "read_section")

    print("| 指标 | 我们 DeepreadQA | CAS DeepRead |")
    print("|---|---|---|")
    print(f"| mean_score | **{ours['mean']:.4f}** | **{cas['mean']:.4f}** |")
    print(f"| anchored | {ours['anchored']:.4f} | {cas['anchored']:.4f} |")
    print(f"| ≥0.85 / ≤0.5 | {ours['high']} / {ours['low']} | {cas['high']} / {cas['low']} |")
    print(f"| 轮数/题 | {bo['rounds']:.1f} | {bc['rounds']:.1f} |")
    print(f"| 工具调用/题 | {bo['calls']:.1f} | {bc['calls']:.1f} |")
    print(f"| token/题 | {bo['tokens']:.0f} | {bc['tokens']:.0f} |")
    print(f"| S_s→r | {bo['s2r']:.3f} | {bc['s2r']:.3f} |")
    print(f"| C_s/C_r | {bo['cs_cr']:.2f} | {bc['cs_cr']:.2f} |")
    print(f"\nours tools: {bo['hist']}")
    print(f"cas  tools: {bc['hist']}")

    both = set(ours["per"]) & set(cas["per"])
    diffs = sorted(((ours["per"][i] - cas["per"][i], i) for i in both))
    wins = sum(1 for d, _ in diffs if d > 0.05)
    losses = sum(1 for d, _ in diffs if d < -0.05)
    print(f"\nper-item: ours wins {wins}, cas wins {losses}, ties {len(both)-wins-losses} (|Δ|≤0.05)")
    print("cas best-5 vs ours:", [(i, round(-d, 2)) for d, i in diffs[:5]])
    print("ours best-5 vs cas:", [(i, round(d, 2)) for d, i in diffs[-5:]])


if __name__ == "__main__":
    main()
