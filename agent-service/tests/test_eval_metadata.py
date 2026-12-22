"""评测元数据：答题卡/成绩单记录题目ID与题集版本，旧缓存与过期版本被拒绝"""

import asyncio
import json

import pytest

import rag_eval.baseline as baseline
import rag_eval.evaluate as evaluate
from rag_eval.baseline import current_dataset_fingerprint
from rag_eval.evaluate import FastResult, FullResult, _row_identity, _validate_dataset_metadata


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class TestRowIdentity:
    def test_missing_metadata_raises(self):
        with pytest.raises(ValueError):
            _row_identity({"user_input": "问题"})

    def test_reads_question_id_and_fingerprint(self):
        assert _row_identity({"question_id": " q-1 ", "dataset_fingerprint": " fp "}) == (
            "q-1",
            "fp",
        )

    def test_result_models_carry_identity_fields(self):
        fast = FastResult(
            question_id="q-1",
            dataset_fingerprint="fp",
            context_recall=0.8,
            faithfulness=0.9,
        )
        full = FullResult(
            question_id="q-1",
            dataset_fingerprint="fp",
            context_recall=0.8,
            faithfulness=0.9,
            context_precision=0.8,
            context_entity_recall=0.8,
            answer_relevancy=0.8,
            noise_sensitivity=0.1,
        )

        assert fast.model_dump()["question_id"] == "q-1"
        assert fast.model_dump()["dataset_fingerprint"] == "fp"
        assert full.model_dump()["question_id"] == "q-1"
        assert full.model_dump()["dataset_fingerprint"] == "fp"


class TestDatasetMetadataValidation:
    def test_current_dataset_passes(self):
        fingerprint = current_dataset_fingerprint()
        _validate_dataset_metadata(
            FakeDataset(
                [
                    {"question_id": "q-1", "dataset_fingerprint": fingerprint},
                    {"question_id": "q-2", "dataset_fingerprint": fingerprint},
                ]
            )
        )

    def test_old_dataset_without_metadata_rejected(self):
        with pytest.raises(SystemExit):
            _validate_dataset_metadata(FakeDataset([{"user_input": "问题"}]))

    def test_stale_fingerprint_rejected(self):
        with pytest.raises(SystemExit):
            _validate_dataset_metadata(
                FakeDataset([{"question_id": "q-1", "dataset_fingerprint": "old"}])
            )

    def test_duplicate_question_id_rejected(self):
        fingerprint = current_dataset_fingerprint()
        with pytest.raises(SystemExit):
            _validate_dataset_metadata(
                FakeDataset(
                    [
                        {"question_id": "q-1", "dataset_fingerprint": fingerprint},
                        {"question_id": "q-1", "dataset_fingerprint": fingerprint},
                    ]
                )
            )


class TestRunExperimentPlan:
    def test_partial_scoring_is_rejected_after_plan_recorded(self, tmp_path, monkeypatch):
        from ragas import Dataset

        fingerprint = current_dataset_fingerprint()
        experiments = tmp_path / "experiments"
        monkeypatch.setattr(baseline, "EXPERIMENTS_DIR", experiments)
        monkeypatch.setattr(baseline, "BASELINE_PATH", tmp_path / "baseline.json")
        monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)

        dataset = Dataset(
            name="plan-test", backend="local/csv", root_dir=str(tmp_path / "dataset")
        )
        for index in range(4):
            dataset.append(
                {
                    "user_input": f"问题{index}",
                    "question_id": f"q-{index + 1}",
                    "dataset_fingerprint": fingerprint,
                }
            )

        class PartialRunner:
            """模拟 ragas：计划判 2 题，但其中 1 题判分失败未写入成绩单"""

            async def arun(self, test_dataset, name):
                rows = [test_dataset[i] for i in range(len(test_dataset))]
                experiments.mkdir(parents=True, exist_ok=True)
                (experiments / f"{name}.csv").write_text(
                    "\n".join(
                        [
                            "question_id,dataset_fingerprint,context_recall,faithfulness",
                            f"{rows[0]['question_id']},{rows[0]['dataset_fingerprint']},0.9,0.9",
                        ]
                    ),
                    encoding="utf-8",
                )

        monkeypatch.setattr(evaluate, "run_fast", PartialRunner())

        with pytest.raises(SystemExit) as exc:
            asyncio.run(
                evaluate.run_experiment(
                    dataset, test_size=0.5, metrics="fast", name="partial-run"
                )
            )

        assert exc.value.code == 1
        meta = json.loads(
            (experiments / "partial-run.meta.json").read_text(encoding="utf-8")
        )
        assert meta["planned_question_count"] == 2
        assert len(meta["planned_question_ids"]) == 2
