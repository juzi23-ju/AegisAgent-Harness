#!/usr/bin/env python3
"""Aggregate desensitized collaboration snapshot into deterministic statistics.

Reads:  docs/experiments/collaboration_snapshot.json
Writes: docs/experiments/collaboration_results.json (and prints the same JSON to stdout)

Standard library only; no network, no randomness, stable ordering.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = ROOT / "docs" / "experiments" / "collaboration_snapshot.json"
OUTPUT_PATH = ROOT / "docs" / "experiments" / "collaboration_results.json"

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens")
SEVERITIES = ("p0", "p1", "p2", "p3", "important_ungraded")


def parse_timestamp(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(text)


def duration_minutes(task: dict[str, Any]) -> float | None:
    """started_at -> updated_at in minutes; None when either timestamp is missing."""
    started = parse_timestamp(task.get("started_at"))
    updated = parse_timestamp(task.get("updated_at"))
    if started is None or updated is None:
        return None
    return (updated - started).total_seconds() / 60.0


def round_or_none(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def is_available_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def duration_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(tasks, key=lambda task: task["task_id"])
    durations: list[float] = []
    duration_task_ids: list[int] = []
    missing_started = 0

    for task in ordered:
        if task.get("started_at") is None:
            missing_started += 1
        minutes = duration_minutes(task)
        if minutes is not None:
            durations.append(minutes)
            duration_task_ids.append(task["task_id"])

    mean_min = round_or_none(sum(durations) / len(durations)) if durations else None
    median_min = round_or_none(statistics.median(durations)) if durations else None

    return {
        "sample_count": len(ordered),
        "task_ids": [task["task_id"] for task in ordered],
        "missing_started_at_count": missing_started,
        "duration_sample_count": len(durations),
        "duration_unavailable_count": len(ordered) - len(durations),
        "duration_mean_min": mean_min,
        "duration_median_min": median_min,
        "duration_task_ids": duration_task_ids,
    }


def group_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(tasks, key=lambda task: task["task_id"])
    stats = duration_stats(ordered)

    token_any_available = 0
    token_all_three_available = 0
    token_none_available = 0
    token_field_available = {field: 0 for field in TOKEN_FIELDS}
    cost_available = 0
    cost_zero = 0
    flag_counts: Counter[str] = Counter()

    for task in ordered:
        available_fields = [
            field for field in TOKEN_FIELDS if is_available_number(task.get(field))
        ]
        if available_fields:
            token_any_available += 1
        else:
            token_none_available += 1
        if len(available_fields) == len(TOKEN_FIELDS):
            token_all_three_available += 1
        for field in available_fields:
            token_field_available[field] += 1

        cost = task.get("estimated_cost_usd")
        if is_available_number(cost):
            cost_available += 1
            if cost == 0:
                cost_zero += 1

        for flag in set(task.get("data_quality_flags") or []):
            flag_counts[flag] += 1

    sample_count = len(ordered)
    stats.update(
        {
            "token_any_field_available_count": token_any_available,
            "token_all_three_fields_available_count": token_all_three_available,
            "token_no_field_available_count": token_none_available,
            "token_missing_rate": (
                round(token_none_available / sample_count, 4) if sample_count else None
            ),
            "token_field_available_counts": {
                field: token_field_available[field] for field in TOKEN_FIELDS
            },
            "estimated_cost_available_count": cost_available,
            "estimated_cost_zero_count": cost_zero,
            "data_quality_flag_counts": {
                flag: flag_counts[flag] for flag in sorted(flag_counts)
            },
        }
    )
    return stats


def grouped_stats(
    tasks: Iterable[dict[str, Any]], key_func: Callable[[dict[str, Any]], str]
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        groups[key_func(task)].append(task)
    return {key: group_stats(groups[key]) for key in sorted(groups)}


def round_sort_key(round_label: Any) -> tuple[int, str]:
    text = str(round_label)
    match = re.fullmatch(r"R(\d+)", text)
    if match:
        return (int(match.group(1)), text)
    return (10**9, text)


def aggregate_review_rounds(
    rounds: list[dict[str, Any]], projects: list[str]
) -> dict[str, Any]:
    by_project: dict[str, Any] = {}
    for project in projects:
        project_rounds = sorted(
            (record for record in rounds if record.get("project") == project),
            key=lambda record: round_sort_key(record.get("round")),
        )
        severity_totals = {
            severity: sum(int(record.get(severity) or 0) for record in project_rounds)
            for severity in SEVERITIES
        }
        for record in project_rounds:
            computed_total = sum(int(record.get(severity) or 0) for severity in SEVERITIES)
            snapshot_total = record.get("total_findings")
            if snapshot_total is not None and int(snapshot_total) != computed_total:
                raise ValueError(
                    f"Snapshot total_findings mismatch for {project} {record.get('round')}: "
                    f"{snapshot_total} != {computed_total}"
                )

        sequence = [
            int(record.get("total_findings", 0))
            for record in project_rounds
        ]
        rounds_with_findings = sum(1 for value in sequence if value > 0)
        rounds_total = len(project_rounds)
        total_findings = sum(sequence)

        detailed_rounds = []
        for record in project_rounds:
            item = {
                "round": record.get("round"),
                "total_findings": int(record.get("total_findings", 0)),
            }
            for severity in SEVERITIES:
                item[severity] = int(record.get(severity) or 0)
            detailed_rounds.append(item)

        by_project[project] = {
            "rounds_total": rounds_total,
            **severity_totals,
            "total_findings": total_findings,
            "round_labels": [record.get("round") for record in project_rounds],
            "findings_per_round_sequence": sequence,
            "rounds_with_findings": rounds_with_findings,
            "rounds_without_findings": rounds_total - rounds_with_findings,
            "rounds_with_findings_share": (
                round(rounds_with_findings / rounds_total, 4)
                if rounds_total
                else None
            ),
            "rounds": detailed_rounds,
        }

    total_severity = {
        severity: sum(by_project[project][severity] for project in projects)
        for severity in SEVERITIES
    }
    total_rounds = sum(by_project[project]["rounds_total"] for project in projects)
    total_findings = sum(by_project[project]["total_findings"] for project in projects)
    total_rounds_with_findings = sum(
        by_project[project]["rounds_with_findings"] for project in projects
    )

    return {
        "by_project": by_project,
        "totals": {
            "projects": projects,
            "rounds_total": total_rounds,
            **total_severity,
            "total_findings": total_findings,
            "rounds_with_findings": total_rounds_with_findings,
            "rounds_without_findings": total_rounds - total_rounds_with_findings,
            "rounds_with_findings_share": (
                round(total_rounds_with_findings / total_rounds, 4)
                if total_rounds
                else None
            ),
        },
    }


def build_result(snapshot: dict[str, Any]) -> dict[str, Any]:
    tasks = sorted(snapshot.get("tasks", []), key=lambda task: task["task_id"])
    completed = [task for task in tasks if task.get("status") == "completed"]
    in_progress = [task for task in tasks if task.get("status") != "completed"]

    # Completed-only aggregates by workflow_type, project, and their intersection.
    by_workflow_type = grouped_stats(completed, lambda task: task["workflow_type"])
    by_project = grouped_stats(completed, lambda task: task["project"])

    workflow_types = sorted({task["workflow_type"] for task in tasks})
    projects = sorted({task["project"] for task in tasks})
    by_workflow_and_project: dict[str, dict[str, dict[str, Any]]] = {}
    for workflow_type in workflow_types:
        rows: dict[str, dict[str, Any]] = {}
        for project in projects:
            subset = [
                task
                for task in completed
                if task["workflow_type"] == workflow_type
                and task["project"] == project
            ]
            if subset:
                rows[project] = group_stats(subset)
        if rows:
            by_workflow_and_project[workflow_type] = rows

    # In-progress samples are reported separately and never enter duration/token/cost stats.
    in_progress_by_workflow = Counter(task["workflow_type"] for task in in_progress)
    in_progress_by_project = Counter(task["project"] for task in in_progress)
    in_progress_section = {
        "sample_count": len(in_progress),
        "task_ids": [task["task_id"] for task in in_progress],
        "by_workflow_type": {
            key: in_progress_by_workflow[key] for key in sorted(in_progress_by_workflow)
        },
        "by_project": {
            key: in_progress_by_project[key] for key in sorted(in_progress_by_project)
        },
        "excluded_from_completed_duration_and_token_stats": True,
        "note": (
            "进行中样本（#65-#68）单独计数，不进入完成率/耗时/token/成本统计；"
            "其 started_at 与 updated_at 相同，耗时 0 不具统计意义。"
        ),
    }

    # independent_review duration, with and without aggregate multi-round tasks.
    independent_all = [
        task for task in completed if task["workflow_type"] == "independent_review"
    ]
    independent_non_aggregate = [
        task
        for task in independent_all
        if "aggregate_multi_round_task" not in (task.get("data_quality_flags") or [])
    ]
    independent_aggregate = [
        task
        for task in independent_all
        if "aggregate_multi_round_task" in (task.get("data_quality_flags") or [])
    ]

    independent_review_by_project: dict[str, Any] = {}
    for project in projects:
        project_tasks = [task for task in independent_all if task["project"] == project]
        if not project_tasks:
            continue
        project_non_aggregate = [
            task
            for task in project_tasks
            if "aggregate_multi_round_task"
            not in (task.get("data_quality_flags") or [])
        ]
        project_aggregate = [
            task
            for task in project_tasks
            if "aggregate_multi_round_task" in (task.get("data_quality_flags") or [])
        ]
        independent_review_by_project[project] = {
            "including_aggregate_multi_round": duration_stats(project_tasks),
            "excluding_aggregate_multi_round": duration_stats(project_non_aggregate),
            "aggregate_multi_round_only": duration_stats(project_aggregate),
        }

    independent_review_section = {
        "metric_note": (
            "耗时口径为完成的 independent_review 任务 started_at→updated_at（分钟）；"
            "缺 started_at 的样本只计数、不补值，均值/中位数仅基于有耗时样本。"
        ),
        "aggregate_accounting_note": (
            "aggregate_multi_round_task（#38-#42）的 updated_at 是整组收尾时间，"
            "不是单轮独立审查耗时，聚合单耗时不能解释为单轮耗时。"
        ),
        "all_projects": {
            "including_aggregate_multi_round": duration_stats(independent_all),
            "excluding_aggregate_multi_round": duration_stats(independent_non_aggregate),
            "aggregate_multi_round_only": duration_stats(independent_aggregate),
        },
        "by_project": independent_review_by_project,
    }

    # Nine review rounds per project and harness fix commits.
    review_rounds = snapshot.get("review_rounds", [])
    review_projects = sorted({record.get("project") for record in review_rounds})
    review_summary = aggregate_review_rounds(review_rounds, review_projects)

    fix_commits = list(snapshot.get("harness_review_fix_commits", []))
    review_summary["rework_and_fix"] = {
        "review_fix_commit_count": len(fix_commits),
        "review_fix_commit_list_length": len(fix_commits),
        "review_fix_commits_snapshot_order": fix_commits,
        "review_fix_commit_project": "harness",
        "review_rounds_total": review_summary["totals"]["rounds_total"],
        "review_rounds_by_project": {
            project: review_summary["by_project"][project]["rounds_total"]
            for project in review_projects
        },
        "note": (
            "审查修复 commit 数为快照 harness_review_fix_commits 列表长度；"
            "快照未提供 data-platform 的同类 commit 列表，不能外推到 data-platform。"
        ),
    }

    harness_r9_p1 = 0
    for record in review_rounds:
        if record.get("project") == "harness" and record.get("round") == "R9":
            harness_r9_p1 = int(record.get("p1") or 0)
            break
    review_summary["annotations"] = [
        {
            "project": "harness",
            "round": "R9",
            "severity": "p1",
            "count": harness_r9_p1,
            "note": (
                "快照外已知事实：harness R9 的 P1 多为文档口径问题，不是同等程度的代码缺陷；"
                "来源：项目记录（快照外）。"
            ),
            "source": "项目记录（快照外）",
        }
    ]
    review_summary["pre_review_events"] = snapshot.get("pre_review_events", [])

    # Data quality flags observed in the snapshot.
    flag_task_ids: dict[str, list[int]] = defaultdict(list)
    for task in tasks:
        for flag in set(task.get("data_quality_flags") or []):
            flag_task_ids[flag].append(task["task_id"])
    data_quality_flags = {
        "counts": {
            flag: len(flag_task_ids[flag]) for flag in sorted(flag_task_ids)
        },
        "task_ids_by_flag": {
            flag: sorted(flag_task_ids[flag]) for flag in sorted(flag_task_ids)
        },
    }

    completed_duration_total = sum(
        stats["duration_sample_count"] for stats in by_workflow_type.values()
    )
    unmeasurable = [
        {
            "metric": "交付耗时提升%",
            "status": "不可测",
            "reason": "无同任务单 Agent 受控基线；无法构造同一任务的协作 vs 单 Agent 反事实比较。",
        },
        {
            "metric": "缺陷率降低%",
            "status": "不可测",
            "reason": (
                "无同任务单 Agent 受控基线；审修发现数取决于审查轮次与深度，"
                "不能直接当作缺陷率。"
            ),
        },
        {
            "metric": "Token 节省%",
            "status": "不可测",
            "reason": (
                "无同任务单 Agent 受控基线；token 字段缺失且存在合并记账/仅 cache_read 字段"
                "等口径差异。"
            ),
        },
        {
            "metric": "缺陷逃逸率",
            "status": "不可测",
            "reason": "无上线后缺陷记录，无法判断审查漏检或逃逸到生产的问题。",
        },
        {
            "metric": "单任务真实成本",
            "status": "不可测",
            "reason": (
                "token 字段多有缺失，estimated_cost_usd 口径不一（null、0 与合并记账并存），"
                "无法还原单任务真实成本。"
            ),
        },
    ]

    measurable_scope = [
        "任务/样本计数，以及 completed 与进行中（#65-#68）分开计数",
        "有 started_at 与 updated_at 的 completed 样本的耗时中位数/均值（缺 started 不补值）",
        "token 三字段的样本级任一可用数、三字段齐全数与缺失率（字段级可用数也列出）",
        "estimated_cost_usd 非空计数（不等于真实成本；零值单独计数）",
        "九轮审修的 P0/P1/P2/P3/important_ungraded 汇总、总发现数、每轮发现数序列与有发现轮次占比",
        "审查修复 commit 列表长度与审修轮次总数",
    ]

    definitions = {
        "completed_vs_in_progress": (
            "completed 与进行中样本分开；进行中（#65-#68）不进入完成率/耗时/token/成本统计。"
            "脚本不计算跨状态完成率，只分别报告状态计数。"
        ),
        "duration": (
            "耗时=completed 任务的 started_at→updated_at 分钟数；仅计两个时间戳都存在的样本，"
            "缺 started_at 只计数、不补值；均值/中位数仅基于有耗时样本。"
        ),
        "token_missing_rate": (
            "token_missing_rate = input_tokens/output_tokens/cache_read_tokens 三字段均不可用的"
            "完成任务数 / 该组完成任务样本数；token_any_field_available_count 为至少一个字段非空，"
            "token_all_three_fields_available_count 为三字段齐全。"
        ),
        "estimated_cost": (
            "estimated_cost_available_count = estimated_cost_usd 非 null 的完成任务数；"
            "estimated_cost_zero_count 为其中值为 0 的数量；0 不代表可靠成本。"
        ),
        "independent_review": (
            "independent_review 耗时同时给出含聚合多轮任务与剔除 aggregate_multi_round_task 两版；"
            "聚合单的 updated_at 是整组收尾时间，不是单轮耗时。"
        ),
        "review_rounds": (
            "审修汇总来自快照 review_rounds（每项目 R1-R9）；总发现数按严重度计数求和并与"
            "快照 total_findings 校验一致。harness R9 的 P1 多为文档口径问题，来源为项目记录（快照外）。"
        ),
        "review_fix_commits": (
            "审查修复 commit 数 = 快照 harness_review_fix_commits 列表长度；"
            "该列表仅覆盖 harness。"
        ),
        "unmeasurable": (
            "无同任务单 Agent 受控基线，交付耗时提升%、缺陷率降低%、Token 节省% 均不可测；"
            "无上线后缺陷记录，缺陷逃逸率不可测；token 缺失且估算口径不一，单任务真实成本不可测。"
        ),
    }

    result = {
        "schema_version": "1.0",
        "metadata": {
            "snapshot_file": "docs/experiments/collaboration_snapshot.json",
            "snapshot_generated_at": snapshot.get("snapshot_generated_at"),
            "snapshot_source": snapshot.get("source"),
            "snapshot_privacy": snapshot.get("privacy"),
            "generated_by": "scripts/experiments/collaboration_analysis.py",
            "deterministic": True,
            "no_randomness_or_network": True,
        },
        "classification_notes": snapshot.get("classification_notes", {}),
        "sample_overview": {
            "total_tasks": len(tasks),
            "completed_tasks": len(completed),
            "in_progress_tasks": len(in_progress),
            "in_progress_task_ids": [task["task_id"] for task in in_progress],
            "completed_duration_sample_count": completed_duration_total,
            "completed_missing_started_at_count": sum(
                stats["missing_started_at_count"] for stats in by_workflow_type.values()
            ),
            "status_counts": {
                status: sum(1 for task in tasks if task.get("status") == status)
                for status in sorted({task.get("status") for task in tasks})
            },
            "note": (
                "completed 样本用于分组聚合；进行中样本单独列示，不进入完成率/耗时统计。"
            ),
        },
        "completed_aggregates": {
            "overall": group_stats(completed),
            "by_workflow_type": by_workflow_type,
            "by_project": by_project,
            "by_workflow_type_and_project": by_workflow_and_project,
        },
        "in_progress_samples": in_progress_section,
        "independent_review_duration": independent_review_section,
        "review_rounds": review_summary,
        "data_quality_flags": data_quality_flags,
        "measurable_scope": measurable_scope,
        "unmeasurable": unmeasurable,
        "definitions": definitions,
    }
    return result


def main() -> None:
    with SNAPSHOT_PATH.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    result = build_result(snapshot)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()