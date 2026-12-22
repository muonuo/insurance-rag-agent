"""评测基线与门禁：均值、方向判定、无效成绩校验、逐题/版本核对与判卷完整性"""

import json
import math

import pytest

from rag_eval import baseline as bl

CURRENT_FP = "fp-current"
DEFAULT_QIDS = ("q-1", "q-2", "q-3")


def write_experiment(
    dir_path,
    name,
    rows,
    header,
    *,
    question_ids=None,
    planned_question_ids=None,
    fingerprints="fp-test",
    include_metadata=True,
    write_plan=True,
):
    dir_path.mkdir(parents=True, exist_ok=True)
    path = dir_path / f"{name}.csv"
    out_header = list(header)
    out_rows = [list(row) for row in rows]
    if include_metadata:
        ids = question_ids or [f"q-{index + 1}" for index in range(len(out_rows))]
        if isinstance(fingerprints, str):
            fps = [fingerprints] * len(out_rows)
        else:
            fps = list(fingerprints)
        out_header = ["question_id", "dataset_fingerprint", *out_header]
        out_rows = [
            [ids[index], fps[index], *out_rows[index]]
            for index in range(len(out_rows))
        ]
    lines = [",".join(out_header)]
    lines.extend(",".join(str(v) for v in row) for row in out_rows)
    path.write_text("\n".join(lines), encoding="utf-8")
    if include_metadata and write_plan:
        planned = (
            list(planned_question_ids)
            if planned_question_ids is not None
            else list(ids)
        )
        meta = {
            "experiment": name,
            "dataset_fingerprint": fps[0],
            "planned_question_ids": planned,
        }
        (dir_path / f"{name}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
    return path


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    experiments = tmp_path / "experiments"
    monkeypatch.setattr(bl, "EXPERIMENTS_DIR", experiments)
    monkeypatch.setattr(bl, "BASELINE_PATH", tmp_path / "baseline.json")
    return experiments


class TestReadExperiment:
    def test_averages_numeric_columns(self, sandbox):
        write_experiment(
            sandbox,
            "run-a",
            [[0.8, 0.6], [0.6, 0.4]],
            ["faithfulness", "context_recall"],
            fingerprints="fp-run-a",
        )

        report = bl.read_experiment("run-a")

        assert report.metrics["faithfulness"].mean == pytest.approx(0.7)
        assert report.metrics["context_recall"].mean == pytest.approx(0.5)
        assert report.metrics["faithfulness"].count == 2
        assert report.dataset_fingerprint == "fp-run-a"
        assert report.question_ids == ("q-1", "q-2")
        assert report.planned_question_ids == ("q-1", "q-2")

    def test_ignores_non_numeric_columns(self, sandbox):
        write_experiment(
            sandbox,
            "run-b",
            [[0.9, "trace-123"]],
            ["faithfulness", "trace_id"],
        )

        report = bl.read_experiment("run-b")

        assert set(report.metrics) == {"faithfulness"}

    def test_missing_file_raises(self, sandbox):
        with pytest.raises(FileNotFoundError):
            bl.read_experiment("nope")

    def test_nan_value_is_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "run-nan",
            [[0.8, 0.8], [0.9, "nan"]],
            ["faithfulness", "context_recall"],
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("run-nan")

        assert any("不是有限数值" in problem for problem in exc.value.problems)

    def test_missing_cell_reduces_valid_count_and_is_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "run-missing-cell",
            [[0.8, 0.8], [0.9, ""]],
            ["faithfulness", "context_recall"],
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("run-missing-cell")

        assert any("有效题数" in problem for problem in exc.value.problems)

    def test_old_experiment_without_metadata_columns_is_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "legacy",
            [[0.8, 0.8]],
            ["faithfulness", "context_recall"],
            include_metadata=False,
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("legacy")

        assert any("缺少题集元数据列" in problem for problem in exc.value.problems)

    def test_duplicate_question_id_is_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "duplicate",
            [[0.8, 0.8], [0.8, 0.8]],
            ["faithfulness", "context_recall"],
            question_ids=["q-1", "q-1"],
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("duplicate")

        assert any("重复题目ID" in problem for problem in exc.value.problems)

    def test_mixed_dataset_versions_are_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "mixed",
            [[0.8, 0.8], [0.8, 0.8]],
            ["faithfulness", "context_recall"],
            fingerprints=["fp-a", "fp-b"],
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("mixed")

        assert any("题集版本不一致" in problem for problem in exc.value.problems)

    def test_missing_plan_file_is_invalid(self, sandbox):
        write_experiment(
            sandbox,
            "no-plan",
            [[0.8, 0.8]],
            ["faithfulness", "context_recall"],
            write_plan=False,
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("no-plan")

        assert any("缺少判卷计划" in problem for problem in exc.value.problems)

    @pytest.mark.parametrize(
        ("mode", "include_full_metrics", "expected_error"),
        [
            ("fast", False, None),
            ("full", True, None),
            ("full", False, "full 成绩单缺少必需指标"),
            (None, False, "判卷计划文件格式无效"),
        ],
    )
    def test_checks_scoring_mode_and_plan_format(
        self, sandbox, mode, include_full_metrics, expected_error
    ):
        columns = ["faithfulness", "context_recall"]
        if include_full_metrics:
            columns += [
                "context_precision",
                "context_entity_recall",
                "answer_relevancy",
                "noise_sensitivity",
            ]
        write_experiment(sandbox, "scored", [[0.8] * len(columns)], columns)
        if mode is None:
            bl.experiment_meta_path("scored").write_text("null", encoding="utf-8")
        else:
            bl.save_experiment_plan(
                "scored", dataset_fingerprint="fp-test", question_ids=["q-1"], metrics=mode
            )

        if expected_error:
            with pytest.raises(bl.EvalValidationError, match=expected_error):
                bl.read_experiment("scored")
        else:
            report = bl.read_experiment("scored")
            assert set(report.metrics) == set(columns)

    def test_planned_but_missing_scored_question_is_invalid(self, sandbox):
        # 计划判 2 题，实际只有 1 题出分（判分失败被丢弃）→ 判卷不完整
        write_experiment(
            sandbox,
            "partial",
            [[0.8, 0.9]],
            ["faithfulness", "context_recall"],
            question_ids=["q-1"],
            planned_question_ids=["q-1", "q-2"],
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.read_experiment("partial")

        problems = "；".join(exc.value.problems)
        assert "判卷不完整" in problems
        assert "计划判 2 题，实际出分 1 题" in problems
        assert "q-2" in problems

    def test_single_planned_question_is_valid(self, sandbox):
        write_experiment(
            sandbox,
            "single",
            [[0.8, 0.9]],
            ["faithfulness", "context_recall"],
            question_ids=["q-1"],
            planned_question_ids=["q-1"],
            fingerprints="fp-single",
        )

        report = bl.read_experiment("single")

        assert report.question_ids == ("q-1",)
        assert report.planned_question_ids == ("q-1",)


class TestBaselineRoundtrip:
    def test_save_then_load(self, sandbox):
        write_experiment(
            sandbox,
            "base",
            [[0.8, 0.8]],
            ["faithfulness", "context_recall"],
            fingerprints="fp-base",
        )
        report = bl.read_experiment("base")

        bl.save_baseline("base", report, note="首版")
        loaded = bl.load_baseline()

        assert loaded["experiment"] == "base"
        assert loaded["note"] == "首版"
        assert loaded["metrics"]["faithfulness"]["mean"] == pytest.approx(0.8)
        assert loaded["dataset_fingerprint"] == "fp-base"
        assert loaded["question_ids"] == ["q-1"]
        assert loaded["question_count"] == 1

    def test_invalid_metrics_refuse_baseline(self, sandbox):
        report = bl.ExperimentReport(
            metrics={
                "faithfulness": bl.MetricSummary("faithfulness", math.nan, 3),
                "context_recall": bl.MetricSummary("context_recall", 0.8, 3),
            },
            dataset_fingerprint=CURRENT_FP,
            question_ids=DEFAULT_QIDS,
            planned_question_ids=DEFAULT_QIDS,
        )

        with pytest.raises(bl.EvalValidationError):
            bl.save_baseline("bad", report)

    def test_missing_question_ids_refuse_baseline(self, sandbox):
        report = bl.ExperimentReport(
            metrics={
                "faithfulness": bl.MetricSummary("faithfulness", 0.8, 3),
                "context_recall": bl.MetricSummary("context_recall", 0.8, 3),
            },
            dataset_fingerprint=CURRENT_FP,
            question_ids=(),
            planned_question_ids=(),
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.save_baseline("bad", report)

        assert any("缺少题目ID" in problem for problem in exc.value.problems)

    def test_incomplete_plan_refuses_baseline(self, sandbox):
        # 第一次定基线：计划 2 题只出了 1 题的分，也必须拒绝
        report = bl.ExperimentReport(
            metrics={
                "faithfulness": bl.MetricSummary("faithfulness", 0.9, 1),
                "context_recall": bl.MetricSummary("context_recall", 0.9, 1),
            },
            dataset_fingerprint=CURRENT_FP,
            question_ids=("q-1",),
            planned_question_ids=("q-1", "q-2"),
        )

        with pytest.raises(bl.EvalValidationError) as exc:
            bl.save_baseline("partial", report)

        problems = "；".join(exc.value.problems)
        assert "判卷不完整" in problems
        assert "计划判 2 题，实际出分 1 题" in problems

    def test_single_planned_question_can_be_baseline(self, sandbox):
        write_experiment(
            sandbox,
            "single",
            [[0.8, 0.9]],
            ["faithfulness", "context_recall"],
            question_ids=["q-1"],
            planned_question_ids=["q-1"],
            fingerprints="fp-single",
        )
        report = bl.read_experiment("single")

        path = bl.save_baseline("single", report)
        loaded = json.loads(path.read_text(encoding="utf-8"))

        assert loaded["question_count"] == 1
        assert loaded["question_ids"] == ["q-1"]

    def test_missing_baseline_hint(self, sandbox):
        with pytest.raises(FileNotFoundError) as exc:
            bl.load_baseline()

        assert "baseline" in str(exc.value)


class TestCompare:
    def _metrics(self, **values):
        defaults = {"context_recall": 0.80, "faithfulness": 0.80}
        defaults.update(values)
        return {
            name: bl.MetricSummary(name=name, mean=value, count=3)
            for name, value in defaults.items()
        }

    def _baseline(self, fingerprint=CURRENT_FP, question_ids=DEFAULT_QIDS, **values):
        defaults = {"context_recall": 0.80, "faithfulness": 0.80}
        defaults.update(values)
        return {
            "experiment": "base",
            "dataset_fingerprint": fingerprint,
            "question_ids": list(question_ids),
            "metrics": {
                name: {"mean": value, "count": 3} for name, value in defaults.items()
            },
        }

    def _report(
        self,
        metrics=None,
        fingerprint=CURRENT_FP,
        question_ids=DEFAULT_QIDS,
        planned_question_ids=None,
    ):
        return bl.ExperimentReport(
            metrics=metrics if metrics is not None else self._metrics(),
            dataset_fingerprint=fingerprint,
            question_ids=tuple(question_ids),
            planned_question_ids=tuple(
                planned_question_ids
                if planned_question_ids is not None
                else question_ids
            ),
        )

    def _compare(self, current, baseline, threshold=0.05):
        return bl.compare(current, baseline, threshold)

    def test_drop_beyond_threshold_is_regression(self):
        diffs = self._compare(
            self._report(self._metrics(faithfulness=0.80)),
            self._baseline(faithfulness=0.90),
        )

        diff = next(d for d in diffs if d.name == "faithfulness")
        assert diff.is_regression
        assert bl.has_regression(diffs)

    def test_small_drop_is_not_regression(self):
        diffs = self._compare(
            self._report(self._metrics(faithfulness=0.88)),
            self._baseline(faithfulness=0.90),
        )

        diff = next(d for d in diffs if d.name == "faithfulness")
        assert not diff.is_regression

    def test_noise_sensitivity_increase_is_regression(self):
        """noise_sensitivity 越低越好：上升才是退化"""

        diffs = self._compare(
            self._report(self._metrics(noise_sensitivity=0.30)),
            self._baseline(noise_sensitivity=0.20),
        )

        diff = next(d for d in diffs if d.name == "noise_sensitivity")
        assert diff.is_regression

    def test_noise_sensitivity_drop_is_improvement(self):
        diffs = self._compare(
            self._report(self._metrics(noise_sensitivity=0.10)),
            self._baseline(noise_sensitivity=0.20),
        )

        diff = next(d for d in diffs if d.name == "noise_sensitivity")
        assert not diff.is_regression

    def test_extra_metric_not_in_baseline_is_ignored(self):
        diffs = self._compare(
            self._report(self._metrics(faithfulness=0.8, answer_relevancy=0.7)),
            self._baseline(),
        )

        assert [d.name for d in diffs] == ["context_recall", "faithfulness"]

    def test_missing_required_metric_is_invalid(self):
        metrics = self._metrics()
        del metrics["faithfulness"]

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(self._report(metrics), self._baseline())

        assert any("缺少必需指标" in p or "缺少基线指标" in p for p in exc.value.problems)

    def test_nan_current_metric_is_invalid(self):
        metrics = self._metrics()
        metrics["faithfulness"] = bl.MetricSummary("faithfulness", math.nan, 3)

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(self._report(metrics), self._baseline())

        assert any("有限数值" in p for p in exc.value.problems)

    def test_fewer_questions_than_baseline_is_invalid(self):
        metrics = {
            name: bl.MetricSummary(name=name, mean=summary.mean, count=2)
            for name, summary in self._metrics().items()
        }
        report = self._report(metrics, question_ids=("q-1", "q-2"))

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(report, self._baseline())

        problems = "；".join(exc.value.problems)
        assert "逐题核对未通过" in problems
        assert "有效题数不足" in problems

    def test_dataset_version_mismatch_is_invalid(self):
        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(
                self._report(fingerprint="fp-new"),
                self._baseline(fingerprint=CURRENT_FP),
            )

        assert any("题集版本不一致" in p for p in exc.value.problems)

    def test_baseline_missing_dataset_version_is_invalid(self):
        baseline = self._baseline()
        baseline.pop("dataset_fingerprint")

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(self._report(), baseline)

        assert any("缺少题集版本" in p for p in exc.value.problems)

    def test_baseline_missing_question_ids_is_invalid(self):
        baseline = self._baseline()
        baseline.pop("question_ids")

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(self._report(), baseline)

        assert any("缺少题目ID" in p for p in exc.value.problems)

    def test_different_question_set_with_same_count_is_invalid(self):
        # 行数相同但题目被替换：不能只看题数
        report = self._report(question_ids=("q-1", "q-2", "q-9"))

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(report, self._baseline())

        problems = "；".join(exc.value.problems)
        assert "逐题核对未通过" in problems
        assert "q-3" in problems
        assert "q-9" in problems

    def test_duplicate_question_ids_in_report_are_invalid(self):
        report = self._report(question_ids=("q-1", "q-1", "q-2"))

        with pytest.raises(bl.EvalValidationError) as exc:
            self._compare(report, self._baseline())

        assert any("重复题目ID" in p for p in exc.value.problems)


class TestReport:
    def test_report_lists_every_metric(self):
        diffs = [
            bl.MetricDiff("faithfulness", 0.80, 0.90, -0.10, True),
            bl.MetricDiff("context_recall", 0.75, 0.70, 0.05, False),
        ]

        report = bl.format_report(diffs, 0.05)

        assert "faithfulness" in report
        assert "context_recall" in report
        assert "退化" in report
        assert "5%" in report
