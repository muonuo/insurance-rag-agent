"""Bad-case 归因：分类结果、none 过滤、判官失败降级与分数回写"""

import asyncio

import pytest

from app.evaluation import badcase
from app.evaluation.badcase import BadcaseJudgement, BadcaseResult


class FakeJudge:
    def __init__(self, judgement=None, error: Exception | None = None):
        self.judgement = judgement
        self.error = error
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.judgement


class FakeClient:
    def __init__(self):
        self.scores = []

    def create_score(self, **kwargs):
        self.scores.append(kwargs)


@pytest.fixture
def judge(monkeypatch):
    def install(judgement=None, error=None):
        fake = FakeJudge(judgement=judgement, error=error)
        monkeypatch.setattr(badcase, "_judge", fake)
        return fake

    return install


class TestAttribute:
    def test_returns_reason_and_detail(self, judge):
        judge(
            BadcaseJudgement(
                reason="retrieval_failure",
                detail="检索到了其他产品的条款",
                confidence=0.9,
            )
        )

        result = asyncio.run(
            badcase.attribute(
                user_input="小蜜蜂6号的保险责任",
                answer="无法回答",
                contexts=["达尔文12号条款"],
                route_intent="recommendation_plan",
                route_reason="用户咨询条款",
            )
        )

        assert result is not None
        assert result.reason == "retrieval_failure"
        assert result.confidence == pytest.approx(0.9)

    def test_none_reason_returns_none(self, judge):
        judge(BadcaseJudgement(reason="none", detail="无明显问题", confidence=0.4))

        assert asyncio.run(
            badcase.attribute(user_input="q", answer="a", contexts=["c"])
        ) is None

    def test_judge_failure_is_fail_open(self, judge):
        judge(error=RuntimeError("model down"))

        assert asyncio.run(
            badcase.attribute(user_input="q", answer="a", contexts=["c"])
        ) is None

    def test_judge_unavailable_returns_none(self, monkeypatch):
        monkeypatch.setattr(badcase, "_judge", None)
        monkeypatch.setattr(badcase, "_judge_failed", True)

        assert asyncio.run(
            badcase.attribute(user_input="q", answer="a", contexts=["c"])
        ) is None

    def test_route_info_is_included_in_prompt(self, judge):
        fake = judge(
            BadcaseJudgement(reason="instruction_ambiguity", detail="未按格式", confidence=0.6)
        )

        asyncio.run(
            badcase.attribute(
                user_input="帮我看看",
                answer="好的",
                contexts=[],
                route_intent="fallback",
                route_reason="意图不明确",
            )
        )

        payload = fake.calls[0][-1].content
        assert "fallback" in payload
        assert "意图不明确" in payload


class TestUpload:
    def test_writes_categorical_score(self):
        client = FakeClient()
        result = BadcaseResult(
            reason="hallucination", detail="编造了等待期", confidence=0.8
        )

        badcase.upload(result, "trace-1", client=client)

        score = client.scores[0]
        assert score["name"] == "badcase_reason"
        assert score["value"] == "hallucination"
        assert score["data_type"] == "CATEGORICAL"
        assert score["trace_id"] == "trace-1"
        assert score["comment"] == "编造了等待期"
        assert score["metadata"]["confidence"] == 0.8

    def test_missing_trace_is_noop(self):
        client = FakeClient()

        badcase.upload(BadcaseResult("hallucination", "x", 0.5), None, client=client)

        assert client.scores == []

    def test_upload_failure_is_swallowed(self):
        class Boom:
            def create_score(self, **kwargs):
                raise RuntimeError("langfuse down")

        badcase.upload(BadcaseResult("hallucination", "x", 0.5), "t", client=Boom())
