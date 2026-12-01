"""评测基线与门禁：均值计算、方向判定（noise_sensitivity 越低越好）、阈值"""

import json

import pytest

from rag_eval import baseline as bl


def write_experiment(dir_path, name, rows, header):
    dir_path.mkdir(parents=True, exist_ok=True)
    path = dir_path / f"{name}.csv"
    lines = [",".join(header)]
    lines.extend(",".join(str(v) for v in row) for row in rows)
    path.write_text("\n".join(lines), encoding="utf-8")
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
        )

        metrics = bl.read_experiment("run-a")

        assert metrics["faithfulness"].mean == pytest.approx(0.7)
        assert metrics["context_recall"].mean == pytest.approx(0.5)
        assert metrics["faithfulness"].count == 2

    def test_ignores_non_numeric_columns(self, sandbox):
        write_experiment(
            sandbox,
            "run-b",
            [[0.9, "trace-123"]],
            ["faithfulness", "trace_id"],
        )

        metrics = bl.read_experiment("run-b")

        assert set(metrics) == {"faithfulness"}

    def test_missing_file_raises(self, sandbox):
        with pytest.raises(FileNotFoundError):
            bl.read_experiment("nope")


class TestBaselineRoundtrip:
    def test_save_then_load(self, sandbox):
        write_experiment(sandbox, "base", [[0.8]], ["faithfulness"])
        metrics = bl.read_experiment("base")

        bl.save_baseline("base", metrics, note="首版")
        loaded = bl.load_baseline()

        assert loaded["experiment"] == "base"
        assert loaded["note"] == "首版"
        assert loaded["metrics"]["faithfulness"]["mean"] == pytest.approx(0.8)

    def test_missing_baseline_hint(self, sandbox):
        with pytest.raises(FileNotFoundError) as exc:
            bl.load_baseline()

        assert "baseline" in str(exc.value)


class TestCompare:
    def _metrics(self, **values):
        return {
            name: bl.MetricSummary(name=name, mean=value, count=3)
            for name, value in values.items()
        }

    def _baseline(self, **values):
        return {
            "experiment": "base",
            "metrics": {name: {"mean": value, "count": 3} for name, value in values.items()},
        }

    def test_drop_beyond_threshold_is_regression(self):
        diffs = bl.compare(
            self._metrics(faithfulness=0.80), self._baseline(faithfulness=0.90), 0.05
        )

        assert diffs[0].is_regression
        assert bl.has_regression(diffs)

    def test_small_drop_is_not_regression(self):
        diffs = bl.compare(
            self._metrics(faithfulness=0.88), self._baseline(faithfulness=0.90), 0.05
        )

        assert not diffs[0].is_regression

    def test_noise_sensitivity_increase_is_regression(self):
        """noise_sensitivity 越低越好：上升才是退化"""

        diffs = bl.compare(
            self._metrics(noise_sensitivity=0.30),
            self._baseline(noise_sensitivity=0.20),
            0.05,
        )

        assert diffs[0].is_regression

    def test_noise_sensitivity_drop_is_improvement(self):
        diffs = bl.compare(
            self._metrics(noise_sensitivity=0.10),
            self._baseline(noise_sensitivity=0.20),
            0.05,
        )

        assert not diffs[0].is_regression

    def test_metric_missing_from_baseline_is_skipped(self):
        diffs = bl.compare(
            self._metrics(faithfulness=0.8, answer_relevancy=0.7),
            self._baseline(faithfulness=0.8),
            0.05,
        )

        assert [d.name for d in diffs] == ["faithfulness"]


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
