"""Inspect per-case X2Real evaluation outputs and compute official Table 1 / Table 2 metrics.

Works purely from saved JSONL / JSON reports without launching Isaac Sim or loading a model.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any

DESKTOP_SUBCATEGORY_TO_MAJOR: dict[str, str] = {
    "generalization": "Reasoning",
    "visual_reasoning": "Reasoning",
    "language_reasoning": "Reasoning",
    "memory_tracking": "Reasoning",
    "fine_manipulation": "Manipulation",
    "bimanual_collaboration": "Manipulation",
    "tool_use": "Manipulation",
    "dynamic_objects": "Manipulation",
}

# In X2Real Paper Table 1, four OOD expression rows share the public ID `pick_by_attribute` setting.
PAPER_TABLE1_TASK_WEIGHTS: dict[str, int] = {
    "pick_by_attribute": 4,
}


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _read_episodes(path: Path, env: str) -> tuple[list[dict], list[str]]:
    if not path.exists():
        return [], []
    errors: list[str] = []
    rows: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [f"cannot read episode report: {exc}"]
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"invalid JSONL at line {line_no}: {exc}")
            break
        if not isinstance(row, dict) or row.get("env_name") != env:
            errors.append(f"invalid environment or record at line {line_no}")
            break
        kind = row.get("record_type")
        if kind == "summary":
            continue
        if kind != "episode":
            errors.append(f"invalid record type at line {line_no}: {kind!r}")
            break
        index = row.get("episode_index")
        if isinstance(index, bool) or not isinstance(index, int) or index != len(rows):
            errors.append(f"episode indices must be unique and contiguous; line {line_no} has {index!r}")
            break
        if not isinstance(row.get("success"), bool):
            errors.append(f"episode {index} has no boolean success")
            break
        score, maximum = row.get("score"), row.get("max_possible_score")
        if not _number(score) or not _number(maximum) or maximum <= 0:
            errors.append(f"episode {index} has invalid score or max_possible_score")
            break
        rows.append(row)
    return rows, errors


def inspect_case(run_dir: str | Path, case: dict[str, Any], target_episodes: int = 40) -> dict[str, Any]:
    """Inspect one case directory; status is ``complete``, ``incomplete``, or ``invalid``."""
    env = case.get("env")
    if not isinstance(env, str) or not env or Path(env).name != env or env in (".", ".."):
        raise ValueError(f"invalid environment name: {env!r}")
    if isinstance(target_episodes, bool) or not isinstance(target_episodes, int) or target_episodes <= 0:
        raise ValueError("target_episodes must be a positive integer")
    root = Path(run_dir) / "cases" / env
    rows, errors = _read_episodes(root / env / "evaluation_report.jsonl", env)
    if len(rows) > target_episodes:
        errors.append(f"too many episodes: {len(rows)}, expected {target_episodes}")
    result: dict[str, Any] = {
        **case,
        "status": "invalid" if errors else "incomplete",
        "completed_episodes": len(rows),
        "target_episodes": target_episodes,
        "success_count": sum(row["success"] for row in rows),
        "success_rate": (sum(row["success"] for row in rows) / len(rows)) if rows else None,
        "avg_score": (sum(float(row["score"]) for row in rows) / len(rows)) if rows else None,
        "avg_normalized_score_100": (
            100.0 * sum(float(row["score"]) / float(row["max_possible_score"]) for row in rows) / len(rows)
        )
        if rows
        else None,
        "per_stage_pass_rate": None,
        "errors": errors,
    }
    if errors:
        return result
    report_path = root / "benchmark_report.json"
    if not report_path.exists():
        return result
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("results"), list):
            raise ValueError("missing results array")
        entries = report["results"]
        if len(entries) != 1 or not isinstance(entries[0], dict) or entries[0].get("env_name") != env:
            raise ValueError("expected exactly one result matching the case environment")
        entry = entries[0]
        if entry.get("error"):
            result["errors"].append(f"evaluator error: {entry['error']}")
            return result
        evaluation = entry.get("evaluation")
        if not isinstance(evaluation, dict):
            raise ValueError("missing evaluation summary")
        reported_count = evaluation.get("num_episodes")
        if isinstance(reported_count, bool) or not isinstance(reported_count, int):
            raise ValueError("evaluation num_episodes must be an integer")
        if reported_count != len(rows):
            result["errors"].append(f"report has {reported_count} episodes but JSONL has {len(rows)}")
            return result
        if len(rows) == 0:
            return result
        for key, calculated in (
            ("success_count", result["success_count"]),
            ("success_rate", result["success_rate"]),
            ("avg_score", result["avg_score"]),
        ):
            value = evaluation.get(key)
            if not _number(value) or not math.isclose(float(value), float(calculated), abs_tol=0.00011):
                raise ValueError(f"evaluation {key} {value!r} does not match JSONL {calculated!r}")
        stage_rates = evaluation.get("per_stage_pass_rate")
        if not isinstance(stage_rates, dict) or any(not _number(v) or not 0 <= v <= 1 for v in stage_rates.values()):
            raise ValueError("invalid per_stage_pass_rate")
        result["per_stage_pass_rate"] = stage_rates
        if len(rows) == target_episodes:
            result["status"] = "complete"
    except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
        result["status"] = "invalid"
        result["errors"].append(f"invalid benchmark report: {exc}")
    return result


def summarize_desktop_table1(case_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compute X2Real Paper Table 1 hierarchical macro-averages (Eq. 15) over completed Desktop cases."""
    completed = [c for c in case_results if c.get("success_rate") is not None and c.get("avg_normalized_score_100") is not None]
    if len(completed) != len(case_results) or not completed:
        return None
    if any(c.get("subcategory") not in DESKTOP_SUBCATEGORY_TO_MAJOR for c in completed):
        return None

    grp_vals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    grp_sub: dict[str, str] = {}
    for c in completed:
        grp = str(c.get("leaderboard_task") or c["env"])
        grp_vals[grp].append((float(c["success_rate"]) * 100.0, float(c["avg_normalized_score_100"])))
        grp_sub[grp] = str(c["subcategory"])

    def _aggregate(weights: dict[str, int]) -> dict[str, Any]:
        sub_rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for grp, vals in grp_vals.items():
            gsr = statistics.mean(v[0] for v in vals)
            gsc = statistics.mean(v[1] for v in vals)
            sub = grp_sub[grp]
            for _ in range(weights.get(grp, 1)):
                sub_rows[sub].append((gsr, gsc))
        sub_summary: dict[str, dict[str, float]] = {}
        maj_rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for sub, rows in sorted(sub_rows.items()):
            ssr = statistics.mean(r[0] for r in rows)
            ssc = statistics.mean(r[1] for r in rows)
            sub_summary[sub] = {"sr_pct": round(ssr, 2), "score_100": round(ssc, 2)}
            maj_rows[DESKTOP_SUBCATEGORY_TO_MAJOR[sub]].append((ssr, ssc))
        maj_summary = {
            maj: {
                "sr_pct": round(statistics.mean(r[0] for r in rows), 2),
                "score_100": round(statistics.mean(r[1] for r in rows), 2),
            }
            for maj, rows in sorted(maj_rows.items())
        }
        overall_sr = statistics.mean(statistics.mean(r[0] for r in rows) for rows in maj_rows.values())
        overall_sc = statistics.mean(statistics.mean(r[1] for r in rows) for rows in maj_rows.values())
        return {
            "overall": {"sr_pct": round(overall_sr, 2), "score_100": round(overall_sc, 2)},
            "major_categories": maj_summary,
            "subcategories": sub_summary,
        }

    return {
        "paper_table1_38_rows": _aggregate(PAPER_TABLE1_TASK_WEIGHTS),
        "public_35_task_groups": _aggregate({}),
    }


def summarize_mobile_table2(case_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compute X2Real Paper Table 2 3-task average over completed Mobile cases."""
    completed = [c for c in case_results if c.get("success_rate") is not None and c.get("avg_normalized_score_100") is not None]
    if len(completed) != len(case_results) or not completed:
        return None
    avg_sr = statistics.mean(float(c["success_rate"]) * 100.0 for c in completed)
    avg_sc = statistics.mean(float(c["avg_normalized_score_100"]) for c in completed)
    return {
        "average": {"sr_pct": round(avg_sr, 2), "score_100": round(avg_sc, 2)},
        "tasks": {
            str(c.get("leaderboard_task") or c["env"]): {
                "sr_pct": round(float(c["success_rate"]) * 100.0, 2),
                "score_100": round(float(c["avg_normalized_score_100"]), 2),
                "success_count": int(c["success_count"]),
                "completed_episodes": int(c["completed_episodes"]),
            }
            for c in completed
        },
    }


def build_report(run_dir: str | Path, cases: list[dict[str, Any]], target_episodes: int = 40) -> dict[str, Any]:
    if not isinstance(cases, list) or not cases or any(not isinstance(case, dict) for case in cases):
        raise ValueError("cases must be a non-empty list of case objects")
    envs = [case.get("env") for case in cases]
    if any(not isinstance(env, str) for env in envs) or len(set(envs)) != len(envs):
        raise ValueError("case environments must be unique strings")
    results = [inspect_case(run_dir, case, target_episodes) for case in cases]
    complete = all(result["status"] == "complete" for result in results)
    report: dict[str, Any] = {
        "complete": complete,
        "case_count": len(results),
        "complete_cases": sum(result["status"] == "complete" for result in results),
        "target_episodes_per_case": target_episodes,
        "completed_episodes": sum(result["completed_episodes"] for result in results),
        "cases": results,
    }
    if complete:
        board = str(cases[0].get("board") or "")
        if board == "artixon_arm6a_tabletop":
            t1 = summarize_desktop_table1(results)
            if t1 is not None:
                report["table1_summary"] = t1
        elif board == "quanta_x1_mobile":
            t2 = summarize_mobile_table2(results)
            if t2 is not None:
                report["table2_summary"] = t2
    return report


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp_path = handle.name
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def format_summary_text(report: dict[str, Any]) -> str:
    lines = [
        f"Cases complete: {report['complete_cases']}/{report['case_count']} "
        f"(episodes: {report['completed_episodes']}/{report['case_count'] * report['target_episodes_per_case']})"
    ]
    if "table1_summary" in report:
        t1 = report["table1_summary"]["paper_table1_38_rows"]
        ov = t1["overall"]
        reas = t1["major_categories"]["Reasoning"]
        manip = t1["major_categories"]["Manipulation"]
        lines.append(
            f"X2Real Desktop Table 1 (Hierarchical Avg): Overall {ov['sr_pct']:.2f}% / {ov['score_100']:.2f} | "
            f"Reasoning {reas['sr_pct']:.2f}% / {reas['score_100']:.2f} | "
            f"Manipulation {manip['sr_pct']:.2f}% / {manip['score_100']:.2f}"
        )
    elif "table2_summary" in report:
        t2 = report["table2_summary"]
        avg = t2["average"]
        lines.append(f"X2Real Mobile Table 2 Average: {avg['sr_pct']:.2f}% / {avg['score_100']:.2f}")
        for name, vals in t2["tasks"].items():
            lines.append(
                f"  - {name}: {vals['sr_pct']:.2f}% ({vals['success_count']}/{vals['completed_episodes']}) / {vals['score_100']:.2f}"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Defaults to <run-dir>/manifest.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-episodes", type=int, default=40)
    args = parser.parse_args()
    manifest_path = args.manifest or (args.run_dir / "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = build_report(args.run_dir, manifest["cases"], args.target_episodes)
    default_name = "mobile_summary.json" if manifest.get("board") == "quanta_x1_mobile" else "desktop_summary.json"
    output = args.output or (args.run_dir / default_name)
    write_report(output, report)
    print(format_summary_text(report))
    print(f"Report written to: {output}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
