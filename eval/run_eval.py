"""One-command eval (P0.3): `python eval/run_eval.py --static` or `--run run.json`.

- `--static`: hardware-independent baseline (gold stats, corpus inventory,
  config hash, static truncation estimate). Always runnable.
- `--run RUN.json --split dev`: scores a system run file against the gold set.
  Run-file entry: {id, answer, retrieved_ids:[...], evidence_texts:[...],
  latency_ms, abstained:bool}.
- Writes eval/reports/{baseline,report}.json + report.md; `--gate baseline.json`
  fails CI if proxy means regress beyond tolerance.

R1: every claim carries bootstrap 95% CI. R3: default split is dev; test only
with --split test (reported once per milestone, never for tuning).
"""
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from metrics import (  # noqa: E402
    METRICS_VERSION, recall_at_k, mrr, ndcg_at_k, nugget_coverage, citation_stats,
    language_fidelity, numeric_support, mean_ci, paired_diff_ci,
)

ROOT = pathlib.Path(__file__).parent.parent
GOLD = ROOT / "src" / "evaluation_data"
REPORTS = ROOT / "eval" / "reports"
RUN_METRICS = (
    "proxy_nugget_coverage", "proxy_lang_fidelity", "citation_precision", "citation_recall",
    "numeric_supported_rate", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10",
)


def config_hash() -> str:
    h = hashlib.sha256()
    for f in ["src/config/config.py", ".env.example", "requirements.txt"]:
        p = ROOT / f
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def corpus_inventory() -> dict:
    pdfs = sorted((ROOT / "documents").rglob("*.pdf"))
    cats = {}
    for p in pdfs:
        cats[p.parent.name] = cats.get(p.parent.name, 0) + 1
    kb = ROOT / "documents" / "primary_kb"
    kb_n = sum(1 for _ in kb.glob("*.md")) if kb.exists() else 0
    return {"num_pdfs": len(pdfs), "by_category": cats, "primary_kb_md": kb_n}


def static_truncation_estimate() -> dict:
    """Chars/4 token estimate for worst/median prompt assemblies (see AUDIT.md §4)."""
    worst = 900 + 5 * 2120 + 1500 + 5 * 2 * 600
    median = 900 + 5 * 720 + 500 + 2 * 2 * 400
    num_ctx = 4096
    return {
        "num_ctx": num_ctx,
        "worst_case_est_tokens": worst // 4,
        "median_case_est_tokens": median // 4,
        "worst_case_silent_truncation_likely": worst // 4 > num_ctx,
        "note": "chars/4 heuristic; tokenizer-based budgeter is P1.7",
    }


def cmd_static() -> dict:
    gold = json.loads((GOLD / "gold_v1.json").read_text(encoding="utf-8"))
    dev = json.loads((GOLD / "dev.json").read_text(encoding="utf-8"))
    test = json.loads((GOLD / "test.json").read_text(encoding="utf-8"))
    by_lang, by_intent, answerable = {}, {}, 0
    for it in gold:
        by_lang[it["language"]] = by_lang.get(it["language"], 0) + 1
        by_intent[it["intent"]] = by_intent.get(it["intent"], 0) + 1
        answerable += bool(it.get("answerable"))
    return {
        "kind": "static-baseline",
        "metric_version": METRICS_VERSION,
        "config_hash": config_hash(),
        "corpus": corpus_inventory(),
        "gold": {"total": len(gold), "dev": len(dev), "test": len(test),
                 "by_language": by_lang, "by_intent": by_intent,
                 "answerable": answerable, "unanswerable": len(gold) - answerable},
        "truncation": static_truncation_estimate(),
        "coverage_gaps": [
            "chunk-level 0/1/2 relevance labels: not yet collected (needs retrieval run)",
            "human review + kappa: pending (P0.2 remainder)",
            "runtime metrics (latency/VRAM/Recall/nDCG): need target HW + deps",
        ],
    }


def score_run(run_path: pathlib.Path, split: str) -> dict:
    """Score a complete run against known cases using versioned proxy metrics.

    Missing measurements are null with explicit denominators. Invalid/failed
    run entries are rejected instead of silently changing the scored population.
    """
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    gold_path = GOLD / f"{split}.json"
    gold = {g["id"]: g for g in json.loads(gold_path.read_text(encoding="utf-8"))}
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(run, list) or not run:
        raise ValueError("run must contain at least one evaluation record")
    seen = set()
    per_item = []
    judgments = []
    for entry in run:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ValueError("each run record must have a string case ID")
        case_id = entry["id"]
        if case_id not in gold or case_id in seen:
            raise ValueError(f"unknown or duplicate case ID: {case_id}")
        seen.add(case_id)
        if entry.get("status", "ok") != "ok" or not isinstance(entry.get("answer"), str):
            raise ValueError(f"case {case_id} must have a successful answer record")
        for key in ("retrieved_ids", "evidence_texts", "relevant_ids"):
            value = entry.get(key, [])
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"{key} must be a list of strings")
        graded = entry.get("graded_relevance", {})
        if (not isinstance(graded, dict)
                or any(type(v) is not int or v < 0 for v in graded.values())):
            raise ValueError("graded_relevance must map IDs to non-negative integer grades")
        rel = entry.get("relevant_ids", [])
        if any(doc_id in graded and graded[doc_id] == 0 for doc_id in rel):
            raise ValueError("relevant_ids contradicts a zero relevance grade")
        latency = entry.get("latency_ms")
        if latency is not None and (type(latency) not in (int, float)
                                    or not math.isfinite(latency) or latency < 0):
            raise ValueError("latency_ms must be finite and non-negative")
        if "abstained" in entry and type(entry["abstained"]) is not bool:
            raise ValueError("abstained must be a boolean")
        g = gold[case_id]
        ans, ret = entry["answer"], entry.get("retrieved_ids", [])
        relevant = sorted(set(rel) | {doc_id for doc_id, grade in graded.items() if grade > 0})
        rec = {
            "id": case_id, "language": g.get("language"), "intent": g.get("intent"),
            "answerable": g.get("answerable"),
            "proxy_nugget_coverage": nugget_coverage(ans, g["nuggets"]) if g.get("nuggets") else None,
            "proxy_lang_fidelity": language_fidelity(g["question"], ans, g.get("language", "en")),
            **citation_stats(ans, ret), **numeric_support(ans, entry.get("evidence_texts", [])),
            "latency_ms": latency, "abstained": entry.get("abstained", False),
            "recall_at_5": None, "recall_at_10": None, "mrr": None, "ndcg_at_10": None,
            "retrieval_status": "not_applicable",
        }
        if g.get("answerable") and relevant:
            rec.update(recall_at_5=recall_at_k(ret, relevant, 5),
                       recall_at_10=recall_at_k(ret, relevant, 10), mrr=mrr(ret, relevant),
                       retrieval_status="ok")
            if any(graded.values()):
                rec["ndcg_at_10"] = ndcg_at_k(ret, graded, 10)
        per_item.append(rec)
        judgments.append({"id": case_id, "relevant_ids": sorted(set(rel)), "graded_relevance": graded})
    per_item.sort(key=lambda item: item["id"])

    def agg(key, where=lambda row: True):
        population = [row for row in per_item if where(row)]
        vals = [row[key] for row in population if row.get(key) is not None]
        return {**mean_ci(vals), "n": len(vals), "n_total": len(population),
                "status": "ok" if vals else "not_applicable"}

    report = {
        "kind": "run-report", "metric_version": METRICS_VERSION, "split": split,
        "n_scored": len(per_item), "case_ids": [row["id"] for row in per_item],
        "provenance": {
            "run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
            "dataset_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
            "judgments_sha256": hashlib.sha256(json.dumps(
                sorted(judgments, key=lambda row: row["id"]), sort_keys=True,
            ).encode()).hexdigest(),
        },
        "metric_case_ids": {key: [row["id"] for row in per_item if row.get(key) is not None] for key in RUN_METRICS},
        "overall": {key: agg(key) for key in RUN_METRICS}, "slices": {},
    }
    for dim in ("language", "intent"):
        for val in sorted({row[dim] for row in per_item}, key=str):
            report["slices"][f"{dim}={val}"] = {
                "n": sum(1 for row in per_item if row[dim] == val),
                "proxy_nugget_coverage": agg("proxy_nugget_coverage", lambda row, v=val: row[dim] == v),
            }
    lats = sorted(row["latency_ms"] for row in per_item if row["latency_ms"] is not None)
    if lats:
        report["efficiency"] = {"n": len(lats), "p50_ms": lats[len(lats) // 2],
                                "p95_ms": lats[int(0.95 * (len(lats) - 1))]}
    return {"report": report, "per_item": per_item}


def compare_reports(current: dict, baseline: dict, tolerance: float = 0.02) -> list[str]:
    """Return gate failures; incompatible or incomplete measurements fail closed."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("gate tolerance must be finite and non-negative")
    failures = []
    if any(not isinstance(report, dict) or report.get("kind") != "run-report" or report.get("metric_version") != METRICS_VERSION
           for report in (current, baseline)):
        return ["baseline/current must be run reports using metric version " + METRICS_VERSION]
    for report in (current, baseline):
        ids = report.get("case_ids", [])
        if (not isinstance(ids, list) or any(not isinstance(case_id, str) for case_id in ids)
                or not ids or len(ids) != report.get("n_scored") or len(set(ids)) != len(ids)
                or not isinstance(report.get("provenance"), dict)
                or not isinstance(report.get("metric_case_ids"), dict)
                or set(report["metric_case_ids"]) != set(RUN_METRICS)):
            return ["evaluation population/provenance is missing or incomplete"]
        for metric_ids in report["metric_case_ids"].values():
            if (not isinstance(metric_ids, list) or any(not isinstance(case_id, str) for case_id in metric_ids)
                    or len(metric_ids) != len(set(metric_ids))
                    or not set(metric_ids).issubset(ids)):
                return ["metric case populations must be unique subsets of the run cases"]
    for key in ("split", "case_ids", "metric_case_ids"):
        if current.get(key) != baseline.get(key):
            failures.append(f"incompatible {key}")
    for key in ("dataset_sha256", "judgments_sha256"):
        if not current["provenance"].get(key) or current["provenance"].get(key) != baseline["provenance"].get(key):
            failures.append(f"incompatible {key}")
    if failures:
        return failures
    metrics = baseline.get("overall", {})
    if (not isinstance(metrics, dict) or set(metrics) != set(RUN_METRICS)
            or not isinstance(current.get("overall"), dict) or set(current["overall"]) != set(RUN_METRICS)):
        return ["metric populations must match"]
    measured = 0
    for key, before in metrics.items():
        previous_failures = len(failures)
        after = current["overall"][key]
        expected_n = len(current["metric_case_ids"].get(key, []))
        for value in (before, after):
            if (not isinstance(value, dict) or value.get("n") != expected_n
                    or value.get("n_total") != current["n_scored"]):
                failures.append(f"incomplete metric: {key}")
                break
            if expected_n == 0:
                if value.get("status") != "not_applicable" or any(value.get(stat) is not None for stat in ("mean", "lo", "hi")):
                    failures.append(f"invalid inapplicable metric: {key}")
            elif value.get("status") != "ok" or any(
                type(value.get(stat)) not in (int, float) or not math.isfinite(value[stat])
                for stat in ("mean", "lo", "hi")
            ):
                failures.append(f"unmeasured or failed metric: {key}")
            elif not (0 <= value["mean"] <= 1 and 0 <= value["lo"] <= value["hi"] <= 1):
                failures.append(f"invalid metric interval/score: {key}")
        if len(failures) == previous_failures and expected_n:
            measured += 1
            if after["mean"] < before["mean"] - tolerance:
                failures.append(f"{key} {after['mean']:.3f} < baseline {before['mean']:.3f} - tolerance")
    if not measured:
        failures.append("no measured metrics to compare")
    return failures


def to_markdown(obj: dict) -> str:
    lines = ["# Eval report", "", f"kind: `{obj.get('kind')}`"]
    if obj.get("kind") == "static-baseline":
        lines += [f"config_hash: `{obj['config_hash']}`",
                  f"corpus PDFs: {obj['corpus']['num_pdfs']} (+{obj['corpus']['primary_kb_md']} KB .md)",
                  f"gold: {obj['gold']['total']} (dev {obj['gold']['dev']}, test {obj['gold']['test']})",
                  f"truncation worst-case ~{obj['truncation']['worst_case_est_tokens']} tok "
                  f"(silent truncation likely: {obj['truncation']['worst_case_silent_truncation_likely']})",
                  "", "## Coverage gaps"] + [f"- {g}" for g in obj["coverage_gaps"]]
    else:
        r = obj["report"]
        lines.append(f"metric_version: `{r.get('metric_version', 'legacy')}`")
        lines.append(f"split: `{r['split']}`, scored: {r['n_scored']}")
        for k, v in r["overall"].items():
            if v["mean"] is None:
                lines.append(f"- {k}: N/A (n=0/{v.get('n_total', r['n_scored'])})")
            else:
                lines.append(f"- {k}: {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] "
                             f"(n={v.get('n', r['n_scored'])}/{v.get('n_total', r['n_scored'])})")
        lines.append("\n## Slices")
        for k, v in r["slices"].items():
            m = v["proxy_nugget_coverage"]
            if m["mean"] is None:
                lines.append(f"- {k} (n={v['n']}): nugget N/A")
            else:
                lines.append(f"- {k} (n={v['n']}): nugget {m['mean']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--run", type=str, default=None)
    ap.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
    ap.add_argument("--gate", type=str, default=None,
                    help="baseline JSON to compare against; exits 1 on regression > tol")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--output-dir", type=pathlib.Path, default=REPORTS,
                    help="directory for generated reports (default: eval/reports)")
    args = ap.parse_args()
    if args.gate and (not args.run or args.static):
        ap.error("--gate requires --run and cannot be used with --static")
    if args.run and args.static:
        ap.error("choose either --static or --run")
    reports = args.output_dir
    reports.mkdir(parents=True, exist_ok=True)

    if args.static:
        obj = cmd_static()
        (reports / "baseline.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        (reports / "baseline.md").write_text(to_markdown(obj), encoding="utf-8")
        print(json.dumps(obj, ensure_ascii=False, indent=2)[:2000])
        print(f"\nwrote {reports/'baseline.json'}")
        return

    if args.run:
        out = score_run(pathlib.Path(args.run), args.split)
        obj = {"kind": out["report"]["kind"], "report": out["report"]}
        (reports / "report.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        (reports / "report.md").write_text(to_markdown(obj), encoding="utf-8")
        (reports / "per_item.json").write_text(json.dumps(out["per_item"], ensure_ascii=False, indent=2), encoding="utf-8")
        print(to_markdown(obj))
        if args.gate:
            base = json.loads(pathlib.Path(args.gate).read_text(encoding="utf-8"))
            failures = compare_reports(obj["report"], base.get("report", base), args.tol)
            for failure in failures:
                print(f"GATE FAIL: {failure}")
            raise SystemExit(1 if failures else 0)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
