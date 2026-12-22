"""评测基线与回归门禁。

成绩单（experiments/*.csv）只是单次快照，改完 prompt / 检索参数后
无法判断是变好还是变差。这里把一次成绩单固化成 baseline.json，
之后每次判卷都能与之对比；`gate` 在指标退化或成绩无效时返回非 0，可直接接 CI。

成绩单每行记录 question_id 与 dataset_fingerprint（评测生成时写入），
基线固化这两个字段，门禁比较时逐题核对题目集合与题库版本，而不是只看行数
或当前磁盘上的题库文件。

指标方向：除 noise_sensitivity（越低越好）外，其余都是越高越好。
"""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import QUESTIONS_PATH, RESULTS_DIR

BASELINE_PATH = RESULTS_DIR / "baseline.json"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"

# 唯一一个"越低越好"的指标
LOWER_IS_BETTER = {"noise_sensitivity"}

# fast / full 两档都必须包含的核心指标，缺失即视为无效成绩
REQUIRED_METRICS = frozenset({"context_recall", "faithfulness"})
FULL_METRICS = REQUIRED_METRICS | {
    "context_precision",
    "context_entity_recall",
    "answer_relevancy",
    "noise_sensitivity",
}

# 相对退化阈值：默认 5%
DEFAULT_THRESHOLD = 0.05

# 成绩单中用于核对题目与题集版本的元数据列（不参与指标均值）
METADATA_COLUMNS = ("question_id", "dataset_fingerprint")


class EvalValidationError(ValueError):
    """评测成绩无效（缺指标、NaN/Inf、漏题、重复题或题集版本不一致）"""

    def __init__(self, problems: list[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("；".join(self.problems))


def current_dataset_fingerprint(path: Path | None = None) -> str:
    """当前题集版本指纹：题库文件任一字节变化都会得到不同值"""

    target = path or QUESTIONS_PATH
    if not target.exists():
        raise EvalValidationError(f"题集文件不存在: {target}")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def experiment_meta_path(name: str) -> Path:
    """成绩单对应的判卷计划文件路径"""

    return EXPERIMENTS_DIR / f"{name}.meta.json"


def save_experiment_plan(
    name: str,
    *,
    dataset_fingerprint: str,
    question_ids: list[str],
    metrics: str | None = None,
) -> Path:
    """判卷开始前记录本次计划判哪些题，供判完后核对是否漏题"""

    planned = [str(qid).strip() for qid in question_ids]
    if not planned or any(not qid for qid in planned):
        raise EvalValidationError("判卷计划缺少题目ID，无法记录计划")
    duplicates = sorted(
        qid for qid, count in Counter(planned).items() if count > 1
    )
    if duplicates:
        raise EvalValidationError(
            f"判卷计划存在重复题目ID: {', '.join(duplicates[:5])}"
        )
    payload = {
        "experiment": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fingerprint,
        "metrics": metrics,
        "planned_question_ids": sorted(planned),
        "planned_question_count": len(planned),
    }
    path = experiment_meta_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


@dataclass(frozen=True)
class MetricSummary:
    name: str
    mean: float
    count: int


@dataclass(frozen=True)
class ExperimentReport:
    """一次成绩单：指标均值 + 生成时记录的题集版本、题目 ID 与判卷计划"""

    metrics: dict[str, MetricSummary]
    dataset_fingerprint: str
    question_ids: tuple[str, ...]
    planned_question_ids: tuple[str, ...]


@dataclass(frozen=True)
class MetricDiff:
    name: str
    current: float
    baseline: float
    delta: float
    is_regression: bool

    @property
    def arrow(self) -> str:
        # 与展示精度对齐：小于 0.00005 视为无变化，避免浮点噪声显示成 ↑/↓
        if abs(self.delta) < 5e-5:
            return "="
        return "↑" if self.delta > 0 else "↓"


def _is_lower_better(metric: str) -> bool:
    return metric in LOWER_IS_BETTER


def validate_metrics(
    metrics: dict[str, MetricSummary],
    label: str = "成绩单",
    required: frozenset[str] = REQUIRED_METRICS,
) -> list[str]:
    """校验指标完整性：必需指标齐全、数值有限、题数为正且各指标一致"""

    problems: list[str] = []
    if not metrics:
        problems.append(f"{label}没有任何指标数据")
        return problems

    missing = sorted(set(required) - set(metrics))
    if missing:
        problems.append(f"{label}缺少必需指标: {', '.join(missing)}")

    counts: set[int] = set()
    for name, summary in sorted(metrics.items()):
        if not math.isfinite(summary.mean):
            problems.append(f"{label}指标 {name} 均值不是有限数值: {summary.mean}")
        if summary.count <= 0:
            problems.append(f"{label}指标 {name} 有效题数为 0")
        counts.add(summary.count)
    if len(counts) > 1:
        detail = ", ".join(
            f"{name}={summary.count}" for name, summary in sorted(metrics.items())
        )
        problems.append(f"{label}各指标有效题数不一致: {detail}")
    return problems


def read_experiment(name: str) -> ExperimentReport:
    """读取一次成绩单，逐列求均值并收集题目 ID、题集版本与判卷计划。

    - 数值列出现 NaN/Inf、无法解析的值或缺失单元格时判为无效成绩
    - 缺少 question_id / dataset_fingerprint 元数据列、题目 ID 重复或
      版本不一致时同样判为无效成绩
    - 判卷前记录的计划题目（<name>.meta.json）与实际出分题目不一致时，
      视为漏题/多题，判为无效成绩
    """

    path = EXPERIMENTS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"成绩单不存在: {path}")

    columns: dict[str, list[float]] = {}
    numeric_columns: set[str] = set()
    problems: list[str] = []
    total_rows = 0
    question_ids: list[str] = []
    fingerprints: set[str] = set()
    planned_question_ids: list[str] = []
    meta_fingerprint = ""
    scoring_mode = None

    meta_path = experiment_meta_path(name)
    if not meta_path.exists():
        problems.append(
            f"成绩单缺少判卷计划（{meta_path.name}），无法确认是否漏题，请重新运行 evaluate"
        )
    else:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise EvalValidationError(f"判卷计划文件损坏: {meta_path.name}") from None
        else:
            if not isinstance(meta, dict):
                raise EvalValidationError(f"判卷计划文件格式无效: {meta_path.name}")
            else:
                scoring_mode = meta.get("metrics")
                if scoring_mode not in (None, "fast", "full"):
                    problems.append(f"判卷计划评分模式无效: {scoring_mode!r}")
                raw_planned = meta.get("planned_question_ids")
                if (
                    not isinstance(raw_planned, list)
                    or not raw_planned
                    or not all(
                        isinstance(qid, str) and qid.strip() for qid in raw_planned
                    )
                ):
                    problems.append(
                        f"判卷计划缺少 planned_question_ids: {meta_path.name}"
                    )
                else:
                    planned_question_ids = [qid.strip() for qid in raw_planned]
                    plan_duplicates = sorted(
                        qid
                        for qid, count in Counter(planned_question_ids).items()
                        if count > 1
                    )
                    if plan_duplicates:
                        problems.append(
                            f"判卷计划存在重复题目ID: {', '.join(plan_duplicates[:5])}"
                        )
                raw_meta_fp = meta.get("dataset_fingerprint")
                if not isinstance(raw_meta_fp, str) or not raw_meta_fp.strip():
                    problems.append("判卷计划缺少题集版本（dataset_fingerprint）")
                else:
                    meta_fingerprint = raw_meta_fp.strip()

    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing_metadata = [col for col in METADATA_COLUMNS if col not in fieldnames]
        if missing_metadata:
            problems.append(
                "成绩单缺少题集元数据列: "
                f"{', '.join(missing_metadata)}（旧成绩单无法核对题目与版本，请重新运行 evaluate）"
            )
        has_question_id = "question_id" not in missing_metadata
        has_fingerprint = "dataset_fingerprint" not in missing_metadata

        for row_index, row in enumerate(reader, start=1):
            total_rows += 1
            if has_question_id:
                qid = str(row.get("question_id") or "").strip()
                if not qid:
                    problems.append(f"第{row_index}行缺少题目ID（question_id）")
                else:
                    question_ids.append(qid)
            if has_fingerprint:
                fingerprint = str(row.get("dataset_fingerprint") or "").strip()
                if not fingerprint:
                    problems.append(f"第{row_index}行缺少题集版本（dataset_fingerprint）")
                else:
                    fingerprints.add(fingerprint)
            for key, raw in row.items():
                if key is None or raw is None or key in METADATA_COLUMNS:
                    continue
                text = str(raw).strip()
                try:
                    value = float(text)
                except ValueError:
                    continue
                numeric_columns.add(key)
                if not math.isfinite(value):
                    problems.append(
                        f"第{row_index}行指标 {key} 不是有限数值: {text or '空'}"
                    )
                    continue
                columns.setdefault(key, []).append(value)

    if total_rows == 0:
        problems.append("成绩单没有任何数据行")
    if len(fingerprints) > 1:
        problems.append("成绩单内题集版本不一致（dataset_fingerprint 存在多个值）")
    if meta_fingerprint and fingerprints and fingerprints != {meta_fingerprint}:
        problems.append("判卷计划与成绩单的题集版本不一致")
    duplicates = sorted(qid for qid, count in Counter(question_ids).items() if count > 1)
    if duplicates:
        problems.append(f"成绩单存在重复题目ID: {', '.join(duplicates[:5])}")
    if planned_question_ids:
        planned_set = set(planned_question_ids)
        scored_set = set(question_ids)
        if planned_set != scored_set:
            missing = sorted(planned_set - scored_set)
            extra = sorted(scored_set - planned_set)
            detail = f"计划判 {len(planned_set)} 题，实际出分 {len(scored_set)} 题"
            if missing:
                more = f" 等 {len(missing)} 道" if len(missing) > 5 else ""
                detail += f"；缺少题目: {', '.join(missing[:5])}{more}"
            if extra:
                more = f" 等 {len(extra)} 道" if len(extra) > 5 else ""
                detail += f"；多出题目: {', '.join(extra[:5])}{more}"
            problems.append(f"判卷不完整：{detail}")
    for key in sorted(numeric_columns):
        valid = len(columns.get(key, []))
        if valid != total_rows:
            problems.append(
                f"指标 {key} 有效题数 {valid} 与成绩单总行数 {total_rows} 不一致"
            )
    if scoring_mode in ("fast", "full"):
        required = FULL_METRICS if scoring_mode == "full" else REQUIRED_METRICS
        missing_metrics = sorted(required - columns.keys())
        if missing_metrics:
            problems.append(f"{scoring_mode} 成绩单缺少必需指标: {', '.join(missing_metrics)}")
    if problems:
        raise EvalValidationError(problems)

    metrics = {
        key: MetricSummary(name=key, mean=statistics.fmean(values), count=len(values))
        for key, values in columns.items()
        if values
    }
    return ExperimentReport(
        metrics=metrics,
        dataset_fingerprint=next(iter(fingerprints)),
        question_ids=tuple(sorted(question_ids)),
        planned_question_ids=tuple(sorted(planned_question_ids)),
    )


def _validate_report(report: ExperimentReport, label: str) -> list[str]:
    problems = validate_metrics(report.metrics, label)
    if not report.dataset_fingerprint.strip():
        problems.append(f"{label}缺少题集版本（dataset_fingerprint）")
    question_ids = list(report.question_ids)
    if not question_ids:
        problems.append(f"{label}缺少题目ID（question_id）")
    else:
        duplicates = sorted(
            qid for qid, count in Counter(question_ids).items() if count > 1
        )
        if duplicates:
            problems.append(f"{label}存在重复题目ID: {', '.join(duplicates[:5])}")
        counts = {summary.count for summary in report.metrics.values()}
        if len(counts) == 1:
            only = next(iter(counts))
            if only != len(question_ids):
                problems.append(
                    f"{label}指标题数 {only} 与题目ID数 {len(question_ids)} 不一致"
                )

    planned_ids = list(report.planned_question_ids)
    if not planned_ids:
        problems.append(f"{label}缺少判卷计划（planned_question_ids）")
    else:
        plan_duplicates = sorted(
            qid for qid, count in Counter(planned_ids).items() if count > 1
        )
        if plan_duplicates:
            problems.append(
                f"{label}判卷计划存在重复题目ID: {', '.join(plan_duplicates[:5])}"
            )
        planned_set = set(planned_ids)
        scored_set = set(question_ids)
        if planned_set != scored_set:
            missing = sorted(planned_set - scored_set)
            extra = sorted(scored_set - planned_set)
            detail = f"计划判 {len(planned_set)} 题，实际出分 {len(scored_set)} 题"
            if missing:
                more = f" 等 {len(missing)} 道" if len(missing) > 5 else ""
                detail += f"；缺少题目: {', '.join(missing[:5])}{more}"
            if extra:
                more = f" 等 {len(extra)} 道" if len(extra) > 5 else ""
                detail += f"；多出题目: {', '.join(extra[:5])}{more}"
            problems.append(f"{label}判卷不完整：{detail}")
    return problems


def save_baseline(
    experiment: str, report: ExperimentReport, note: str | None = None
) -> Path:
    """把一次成绩单固化为基线；无效成绩拒绝固化"""

    problems = _validate_report(report, "成绩单")
    if problems:
        raise EvalValidationError(problems)

    question_ids = list(report.question_ids)
    payload = {
        "experiment": experiment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": report.dataset_fingerprint,
        "question_count": len(question_ids),
        "question_ids": question_ids,
        "note": note or "",
        "metrics": {
            name: {"mean": round(summary.mean, 6), "count": summary.count}
            for name, summary in report.metrics.items()
        },
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return BASELINE_PATH


def load_baseline() -> dict:
    """读取基线；不存在时给出可执行的提示"""

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"基线不存在: {BASELINE_PATH}\n先固化一次基线: python -m rag_eval.run baseline --name <成绩单名>"
        )
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def _parse_baseline_metrics(baseline: dict) -> tuple[dict[str, MetricSummary], list[str]]:
    problems: list[str] = []
    raw_metrics = baseline.get("metrics") if isinstance(baseline, dict) else None
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        return {}, ["基线缺少指标数据，请重新固化基线"]

    parsed: dict[str, MetricSummary] = {}
    for name, raw in raw_metrics.items():
        if not isinstance(raw, dict):
            problems.append(f"基线指标 {name} 格式无效")
            continue
        try:
            mean = float(raw.get("mean"))
            count = int(raw.get("count", 0))
        except (TypeError, ValueError):
            problems.append(f"基线指标 {name} 的均值或题数无效")
            continue
        parsed[name] = MetricSummary(name=name, mean=mean, count=count)
    return parsed, problems


def _parse_baseline_identity(baseline: dict) -> tuple[str, tuple[str, ...], list[str]]:
    problems: list[str] = []
    if not isinstance(baseline, dict):
        return "", (), ["基线格式无效"]
    fingerprint = baseline.get("dataset_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        problems.append("基线缺少题集版本（dataset_fingerprint），请重新固化基线")
        fingerprint = ""
    raw_ids = baseline.get("question_ids")
    question_ids: tuple[str, ...] = ()
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or not all(isinstance(item, str) and item.strip() for item in raw_ids)
    ):
        problems.append("基线缺少题目ID列表（question_ids），请重新固化基线")
    else:
        question_ids = tuple(raw_ids)
        duplicates = sorted(
            qid for qid, count in Counter(question_ids).items() if count > 1
        )
        if duplicates:
            problems.append(f"基线存在重复题目ID: {', '.join(duplicates[:5])}")
    return fingerprint, question_ids, problems


def validate_comparison(current: ExperimentReport, baseline: dict) -> list[str]:
    """对比前的完整校验：题集版本、逐题身份、必需指标、有限数值、有效题数"""

    problems: list[str] = []
    base_metrics, baseline_problems = _parse_baseline_metrics(baseline)
    problems.extend(baseline_problems)
    if base_metrics:
        problems.extend(validate_metrics(base_metrics, "基线"))

    base_fingerprint, base_ids, identity_problems = _parse_baseline_identity(baseline)
    problems.extend(identity_problems)
    if base_metrics and base_ids:
        counts = {summary.count for summary in base_metrics.values()}
        if len(counts) == 1:
            only = next(iter(counts))
            if only != len(base_ids):
                problems.append(
                    f"基线指标题数 {only} 与题目ID数 {len(base_ids)} 不一致"
                )

    problems.extend(_validate_report(current, "本次成绩单"))

    if (
        base_fingerprint
        and current.dataset_fingerprint
        and base_fingerprint != current.dataset_fingerprint
    ):
        problems.append(
            "题集版本不一致：本次成绩单与基线来自不同题库版本，请重新固化基线或重跑评测"
        )

    if base_ids and current.question_ids:
        base_set = set(base_ids)
        current_set = set(current.question_ids)
        if base_set != current_set:
            missing = sorted(base_set - current_set)
            extra = sorted(current_set - base_set)
            details: list[str] = []
            if missing:
                details.append(
                    f"缺少基线题目 {len(missing)} 道（如 {', '.join(missing[:3])}）"
                )
            if extra:
                details.append(
                    f"多出基线外题目 {len(extra)} 道（如 {', '.join(extra[:3])}）"
                )
            problems.append("逐题核对未通过：" + "；".join(details))

    if base_metrics and current.metrics:
        missing_metrics = sorted(set(base_metrics) - set(current.metrics))
        if missing_metrics:
            problems.append(f"本次成绩单缺少基线指标: {', '.join(missing_metrics)}")
        for name in sorted(set(base_metrics) & set(current.metrics)):
            base_count = base_metrics[name].count
            current_count = current.metrics[name].count
            if base_count > 0 and current_count < base_count:
                problems.append(
                    f"指标 {name} 有效题数不足: 本次 {current_count} < 基线 {base_count}，"
                    "可能有题目漏判或判分失败"
                )
    return problems


def compare(
    current: ExperimentReport,
    baseline: dict,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[MetricDiff]:
    """逐指标对比；先校验成绩有效性，退化判定按指标方向计算相对变化"""

    problems = validate_comparison(current, baseline)
    if problems:
        raise EvalValidationError(problems)

    base_metrics, _ = _parse_baseline_metrics(baseline)
    diffs: list[MetricDiff] = []

    # 以基线的指标集合为准：基线有的指标必须全部参与对比，不能被静默跳过
    for name in sorted(base_metrics):
        summary = current.metrics[name]
        base_mean = base_metrics[name].mean
        delta = summary.mean - base_mean

        if _is_lower_better(name):
            # 越低越好：上升才是退化
            is_regression = base_mean > 0 and (delta / base_mean) > threshold
        else:
            # 越高越好：下降才是退化；基线接近0时退化必然是绝对值问题
            if base_mean <= 1e-9:
                is_regression = summary.mean < base_mean
            else:
                is_regression = (-delta / base_mean) > threshold

        diffs.append(
            MetricDiff(
                name=name,
                current=summary.mean,
                baseline=base_mean,
                delta=delta,
                is_regression=is_regression,
            )
        )

    return sorted(diffs, key=lambda d: d.name)


def format_report(diffs: list[MetricDiff], threshold: float) -> str:
    """渲染对比表；无对比项时给出说明"""

    if not diffs:
        return "没有可对比的指标（基线或成绩单为空）。"

    lines = [
        f"回归对比（退化阈值 {threshold:.0%}）",
        f"{'指标':<24}{'本次':>10}{'基线':>10}{'变化':>12}  状态",
        "-" * 68,
    ]
    for diff in diffs:
        status = "❌ 退化" if diff.is_regression else "✅"
        lines.append(
            f"{diff.name:<24}{diff.current:>10.4f}{diff.baseline:>10.4f}"
            f"   {diff.arrow}{diff.delta:>+10.4f}  {status}"
        )
    return "\n".join(lines)


def has_regression(diffs: list[MetricDiff]) -> bool:
    return any(diff.is_regression for diff in diffs)
