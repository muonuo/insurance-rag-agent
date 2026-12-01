"""评测基线与回归门禁。

成绩单（experiments/*.csv）只是单次快照，改完 prompt / 检索参数后
无法判断是变好还是变差。这里把一次成绩单固化成 baseline.json，
之后每次判卷都能与之对比；`gate` 在指标退化时返回非 0，可直接接 CI。

指标方向：除 noise_sensitivity（越低越好）外，其余都是越高越好。
"""

import csv
import json
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import RESULTS_DIR

BASELINE_PATH = RESULTS_DIR / "baseline.json"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"

# 唯一一个"越低越好"的指标
LOWER_IS_BETTER = {"noise_sensitivity"}

# 相对退化阈值：默认 5%
DEFAULT_THRESHOLD = 0.05


@dataclass(frozen=True)
class MetricSummary:
    name: str
    mean: float
    count: int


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


def read_experiment(name: str) -> dict[str, MetricSummary]:
    """读取一次成绩单，逐列求均值；非数值列自动忽略"""

    path = EXPERIMENTS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"成绩单不存在: {path}")

    columns: dict[str, list[float]] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for key, raw in row.items():
                if key is None or raw is None or not str(raw).strip():
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                columns.setdefault(key, []).append(value)

    return {
        key: MetricSummary(name=key, mean=statistics.fmean(values), count=len(values))
        for key, values in columns.items()
        if values
    }


def save_baseline(
    experiment: str, metrics: dict[str, MetricSummary], note: str | None = None
) -> Path:
    """把一次成绩单固化为基线"""

    payload = {
        "experiment": experiment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": note or "",
        "metrics": {
            name: {"mean": round(summary.mean, 6), "count": summary.count}
            for name, summary in metrics.items()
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


def compare(
    current: dict[str, MetricSummary],
    baseline: dict,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[MetricDiff]:
    """逐指标对比；退化判定按指标方向计算相对变化"""

    base_metrics: dict = baseline.get("metrics", {})
    diffs: list[MetricDiff] = []

    for name, summary in current.items():
        base = base_metrics.get(name)
        if not base:
            continue
        base_mean = float(base.get("mean", 0.0))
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
