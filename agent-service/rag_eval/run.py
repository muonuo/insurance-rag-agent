"""RAG 评测 CLI。

用法（在项目根目录执行）：
  python -m rag_eval.run build [--limit N] [--rebuild]    # 生成答题卡
  python -m rag_eval.run evaluate [--test-size 0.3] [--metrics fast|full] [--name xxx]
  python -m rag_eval.run sample [--index 0]               # 单题跑全 6 指标（冒烟）
  python -m rag_eval.run behavior [--fail-under 0.85]     # Agent 行为评测（路由/工具/合规/引用）
  python -m rag_eval.run baseline --name full-run         # 把一次成绩单固化为基线
  python -m rag_eval.run compare [--name xxx]             # 与基线对比
  python -m rag_eval.run gate [--name xxx] [--threshold 0.05]  # 退化则退出码非0

前置条件：
  - Milvus / PostgreSQL 可访问（答题卡走真实 Agent）
  - Ollama 已启动并拉取 qwen3-embedding:0.6b（判卷向量）
  - .env 中配置 DEEPSEEK_API_KEY
"""

import argparse
import asyncio
import selectors
import sys

import rag_eval.compat  # noqa: F401  必须先于 ragas 加载

# 注意：dataset / evaluate 采用函数内惰性导入。
# 因为 dataset 会导入生产 Agent（进而初始化 Milvus 连接），
# 放在模块顶层会导致没启动 Milvus 时连 `--help` 都跑不了。

# Windows 控制台默认 GBK，输出中文/符号会崩，统一改 UTF-8
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_async(coro):
    """Windows 下 psycopg 异步连接池不支持 ProactorEventLoop，统一用 Selector"""
    loop_factory = (
        (lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
        if sys.platform == "win32"
        else None
    )
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(coro)


def cmd_build(args) -> None:
    from rag_eval.dataset import build_dataset

    run_async(build_dataset(limit=args.limit, rebuild=args.rebuild))


def _rows(dataset) -> list[dict]:
    """把 ragas Dataset 展开成行字典列表"""

    return [dataset[i] for i in range(len(dataset))]


def _rag_only(dataset):
    """RAGAS 只判内容型题目：行为题的 reference 为空，送进去会得 NaN"""

    rows = _rows(dataset)
    rag_rows = [row for row in rows if (row.get("category") or "rag") == "rag"]
    if len(rag_rows) == len(rows):
        return dataset
    if not rag_rows:
        raise SystemExit("答题卡里没有内容型题目（category=rag），RAGAS 无从判卷。")

    import pandas as pd
    from ragas import Dataset

    from rag_eval.config import DATASET_NAME, RESULTS_DIR

    return Dataset.from_pandas(
        pd.DataFrame(rag_rows),
        name=f"{DATASET_NAME}_rag",
        backend="local/csv",
        root_dir=str(RESULTS_DIR),
    )


def cmd_evaluate(args) -> None:
    from rag_eval.dataset import build_dataset, load_cached_dataset
    from rag_eval.evaluate import build_judges, run_experiment

    dataset = load_cached_dataset()
    if dataset is None:
        print("没有缓存答题卡，先现场答题生成...")
        dataset = run_async(build_dataset(limit=args.limit))

    dataset = _rag_only(dataset)

    build_judges()
    run_async(
        run_experiment(
            dataset,
            test_size=args.test_size,
            metrics=args.metrics,
            name=args.name,
        )
    )


def cmd_sample(args) -> None:
    from rag_eval.dataset import load_cached_dataset
    from rag_eval.evaluate import build_judges, score_single

    dataset = load_cached_dataset()
    if dataset is None:
        raise SystemExit("没有缓存答题卡，请先运行: python -m rag_eval.run build")

    dataset = _rag_only(dataset)
    build_judges()
    run_async(score_single(dataset, index=args.index))


def cmd_behavior(args) -> None:
    from rag_eval.behavior import evaluate_behavior, format_report
    from rag_eval.dataset import load_cached_dataset

    dataset = load_cached_dataset()
    if dataset is None:
        raise SystemExit("没有缓存答题卡，请先运行: python -m rag_eval.run build")

    metrics = evaluate_behavior(_rows(dataset))
    print(format_report(metrics))

    if args.fail_under is not None:
        low = [m for m in metrics if m.applicable and m.score < args.fail_under]
        if low:
            detail = "、".join(f"{m.name}({m.score:.1%})" for m in low)
            print(f"\n未达到阈值 {args.fail_under:.0%}：{detail}")
            raise SystemExit(1)


def _resolve_experiment(name: str | None) -> str:
    """未指定成绩单时取最近一次实验，便于改完代码直接跑 gate"""

    if name:
        return name

    from rag_eval.baseline import EXPERIMENTS_DIR

    files = sorted(
        EXPERIMENTS_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not files:
        raise SystemExit(
            f"没有找到任何成绩单: {EXPERIMENTS_DIR}\n请先运行 evaluate 生成。"
        )
    return files[0].stem


def cmd_baseline(args) -> None:
    from rag_eval.baseline import (
        EvalValidationError,
        read_experiment,
        save_baseline,
    )

    try:
        report = read_experiment(args.name)
        path = save_baseline(args.name, report, note=args.note)
    except EvalValidationError as exc:
        print("成绩无效，拒绝固化基线：")
        for problem in exc.problems:
            print(f"- {problem}")
        raise SystemExit(1)
    print(f"基线已固化: {path}（题目数 {len(report.question_ids)}）")
    for name, summary in sorted(report.metrics.items()):
        print(f"  {name:<24}{summary.mean:.4f}  (n={summary.count})")


def _run_compare(args):
    from rag_eval.baseline import (
        EvalValidationError,
        compare,
        format_report,
        load_baseline,
        read_experiment,
    )

    experiment = _resolve_experiment(args.name)
    try:
        current = read_experiment(experiment)
        baseline = load_baseline()
        diffs = compare(current, baseline, threshold=args.threshold)
    except EvalValidationError as exc:
        print(f"评测结果无效（成绩单: {experiment}），门禁无法判定：")
        for problem in exc.problems:
            print(f"- {problem}")
        raise SystemExit(1)

    print(f"对比成绩单: {experiment}  基线: {baseline.get('experiment', 'unknown')}")
    print(format_report(diffs, args.threshold))
    return diffs


def cmd_compare(args) -> None:
    _run_compare(args)


def cmd_gate(args) -> None:
    from rag_eval.baseline import has_regression

    diffs = _run_compare(args)
    if has_regression(diffs):
        print("\n门禁未通过：存在指标退化，请检查本次改动。")
        raise SystemExit(1)
    print("\n门禁通过：没有指标退化。")


def main() -> None:
    parser = argparse.ArgumentParser(description="保险条款 RAG 评测（RAGAS）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="生成答题卡（调 Agent 答题）")
    p_build.add_argument("--limit", type=int, default=None, help="只答前 N 题")
    p_build.add_argument("--rebuild", action="store_true", help="丢弃缓存强制重答")
    p_build.set_defaults(func=cmd_build)

    p_eval = sub.add_parser("evaluate", help="批量判卷出成绩单")
    p_eval.add_argument("--limit", type=int, default=None, help="（无缓存时）只答前 N 题")
    p_eval.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="判卷抽样比例（默认 0.3）",
    )
    p_eval.add_argument(
        "--metrics",
        choices=["fast", "full"],
        default="fast",
        help="fast=2核心指标；full=全6指标（更慢）",
    )
    p_eval.add_argument("--name", default="baseline", help="实验名（成绩单目录名）")
    p_eval.set_defaults(func=cmd_evaluate)

    p_sample = sub.add_parser("sample", help="单题跑全 6 指标（批量前冒烟）")
    p_sample.add_argument("--index", type=int, default=0, help="答题卡行号")
    p_sample.set_defaults(func=cmd_sample)

    p_behavior = sub.add_parser(
        "behavior", help="Agent 行为评测：路由/工具/合规/引用（不调用LLM）"
    )
    p_behavior.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="任一指标低于该通过率时退出码为1（如 0.85）",
    )
    p_behavior.set_defaults(func=cmd_behavior)

    p_baseline = sub.add_parser("baseline", help="把一次成绩单固化为回归基线")
    p_baseline.add_argument("--name", required=True, help="成绩单名（results/experiments 下）")
    p_baseline.add_argument("--note", default=None, help="备注，如本次改动内容")
    p_baseline.set_defaults(func=cmd_baseline)

    for command, handler, help_text in (
        ("compare", cmd_compare, "与基线对比，打印指标变化表"),
        ("gate", cmd_gate, "与基线对比，存在退化时退出码非0（可用于CI）"),
    ):
        parser_cmd = sub.add_parser(command, help=help_text)
        parser_cmd.add_argument(
            "--name", default=None, help="成绩单名；不填则取最近一次实验"
        )
        parser_cmd.add_argument(
            "--threshold",
            type=float,
            default=0.05,
            help="相对退化阈值（默认 0.05 即 5%%）",
        )
        parser_cmd.set_defaults(func=handler)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
