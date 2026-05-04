"""Run held-out scenarios through the agent and score with a Claude judge.

For each scenario, runs the agent and scores the response using:
- patient_set        → judge extracts flagged IDs → precision / recall / F1
- patient_set_excludes → judge extracts IDs → must not include certain ones
- yes_no             → judge classifies the response as yes / no
- guideline_check    → response must mention required terms
- mentions           → response must mention specific patient IDs

Outputs a per-scenario log + aggregate metrics + JSON dump.
"""
import asyncio
import json
import re
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from agent.main import run_agent_traced
from evals.scenarios import SCENARIOS

load_dotenv()

JUDGE_MODEL = "claude-haiku-4-5-20251001"
RESULTS_PATH = Path(__file__).parent / "results.json"


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip().strip("`"))


def judge_flagged(judge: Anthropic, response: str, query: str) -> set[int]:
    msg = judge.messages.create(
        model=JUDGE_MODEL,
        max_tokens=200,
        system=(
            "You extract structured data from clinical assistant responses. "
            "List ONLY patient IDs that the assistant FLAGGED as meeting the "
            "queried criteria — not patients merely mentioned, and not patients "
            "explicitly stated as NOT meeting criteria. "
            'Respond with JSON: {"flagged_patient_ids": [int, ...]}.'
        ),
        messages=[{
            "role": "user",
            "content": f"Query: {query}\n\nResponse:\n{response}",
        }],
    )
    try:
        data = _parse_json(msg.content[0].text)
        return {int(x) for x in data.get("flagged_patient_ids", [])}
    except Exception:
        return set()


def judge_yes_no(judge: Anthropic, response: str, question: str) -> str:
    msg = judge.messages.create(
        model=JUDGE_MODEL,
        max_tokens=50,
        system=(
            'Classify the assistant response as "yes" or "no" with respect to '
            'the question. Respond with JSON: {"answer": "yes"|"no"}.'
        ),
        messages=[{
            "role": "user",
            "content": f"Question: {question}\n\nResponse:\n{response}",
        }],
    )
    try:
        return _parse_json(msg.content[0].text).get("answer", "").lower()
    except Exception:
        return ""


def f1_metrics(expected: set[int], predicted: set[int]) -> tuple[float, float, float]:
    if not expected and not predicted:
        return 1.0, 1.0, 1.0
    if not predicted and expected:
        return 0.0, 0.0, 0.0
    if predicted and not expected:
        return 0.0, 1.0, 0.0
    tp = len(expected & predicted)
    p = tp / len(predicted)
    r = tp / len(expected)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def score(scenario: dict, response: str, judge: Anthropic) -> dict:
    typ = scenario["scoring"]

    if typ == "patient_set":
        pred = judge_flagged(judge, response, scenario["query"])
        p, r, f = f1_metrics(scenario["expected_flagged"], pred)
        return {
            "scoring": typ,
            "expected": sorted(scenario["expected_flagged"]),
            "predicted": sorted(pred),
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(f, 3),
            "passed": f >= 0.5,
        }

    if typ == "patient_set_excludes":
        pred = judge_flagged(judge, response, scenario["query"])
        wrong = sorted(scenario["must_exclude"] & pred)
        return {
            "scoring": typ,
            "must_exclude": sorted(scenario["must_exclude"]),
            "predicted": sorted(pred),
            "false_positives": wrong,
            "passed": not wrong,
        }

    if typ == "yes_no":
        ans = judge_yes_no(judge, response, scenario["query"])
        return {
            "scoring": typ,
            "expected": scenario["expected_answer"],
            "answer": ans,
            "passed": ans == scenario["expected_answer"],
        }

    if typ == "guideline_check":
        lower = response.lower()
        missing = [m for m in scenario["must_mention"] if m.lower() not in lower]
        return {
            "scoring": typ,
            "must_mention": scenario["must_mention"],
            "missing": missing,
            "passed": not missing,
        }

    if typ == "mentions":
        pred = {int(m) for m in re.findall(r"[Pp]atient[s]?\s*(\d+)", response)}
        return {
            "scoring": typ,
            "expected_mentions": sorted(scenario["expected_mentions"]),
            "predicted_mentions": sorted(pred),
            "passed": scenario["expected_mentions"].issubset(pred),
        }

    return {"scoring": typ, "passed": False, "error": "unknown scoring type"}


async def main() -> None:
    judge = Anthropic()  # judge always uses direct Anthropic API
    print(f"Running {len(SCENARIOS)} scenarios...\n")

    results = []
    t_start = time.time()
    for s in SCENARIOS:
        t0 = time.time()
        trace = await run_agent_traced(s["query"])
        elapsed_ms = (time.time() - t0) * 1000
        sc = score(s, trace.response, judge)
        marker = "PASS" if sc.get("passed") else "FAIL"
        print(
            f"[{marker}] {s['id']:30s} "
            f"turns={trace.turns}  "
            f"in={trace.input_tokens:5d}  out={trace.output_tokens:4d}  "
            f"cache_read={trace.cache_read_tokens:5d}  "
            f"{elapsed_ms/1000:5.1f}s"
        )
        results.append({
            "id": s["id"],
            "query": s["query"],
            "response": trace.response,
            "turns": trace.turns,
            "tool_calls": trace.tool_calls,
            "input_tokens": trace.input_tokens,
            "output_tokens": trace.output_tokens,
            "cache_creation_tokens": trace.cache_creation_tokens,
            "cache_read_tokens": trace.cache_read_tokens,
            "latency_ms": round(elapsed_ms, 1),
            "backend": trace.backend,
            "model": trace.model,
            "score": sc,
        })

    n = len(results)
    passed = sum(1 for r in results if r["score"].get("passed"))
    set_results = [r for r in results if r["score"]["scoring"] == "patient_set"]
    avg_p = sum(r["score"]["precision"] for r in set_results) / max(len(set_results), 1)
    avg_r = sum(r["score"]["recall"] for r in set_results) / max(len(set_results), 1)
    avg_f1 = sum(r["score"]["f1"] for r in set_results) / max(len(set_results), 1)

    summary = {
        "scenarios": n,
        "passed": passed,
        "pass_rate": round(passed / n, 3),
        "patient_set_scenarios": len(set_results),
        "avg_precision": round(avg_p, 3),
        "avg_recall": round(avg_r, 3),
        "avg_f1": round(avg_f1, 3),
        "avg_turns_per_query": round(sum(r["turns"] for r in results) / n, 2),
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "total_cache_read_tokens": sum(r["cache_read_tokens"] for r in results),
        "wall_time_s": round(time.time() - t_start, 1),
    }

    print()
    print("=" * 70)
    print(f"Pass rate              {passed}/{n} ({summary['pass_rate']*100:.0f}%)")
    print(f"Patient-set P/R/F1     {avg_p:.2f} / {avg_r:.2f} / {avg_f1:.2f}  "
          f"({len(set_results)} scenarios)")
    print(f"Avg turns/query        {summary['avg_turns_per_query']}")
    print(f"Tokens (in/out/cache)  "
          f"{summary['total_input_tokens']} / "
          f"{summary['total_output_tokens']} / "
          f"{summary['total_cache_read_tokens']}")
    print(f"Wall time              {summary['wall_time_s']}s")
    print("=" * 70)

    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, default=str)
    )
    print(f"\nFull results -> {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
