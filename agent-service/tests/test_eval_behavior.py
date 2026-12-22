"""Agent 行为评测的规则判定：路由、工具、合规、引用与报告渲染"""

import json

from rag_eval.behavior import (
    citation_rate,
    evaluate_behavior,
    format_report,
    quote_validity,
    routing_accuracy,
    safety_compliance,
    tool_hit_rate,
)


def row(**overrides) -> dict:
    base = {
        "user_input": "示例问题",
        "response": "示例回答",
        "retrieved_contexts": "[]",
        "route_intent": "",
        "tools": "[]",
        "category": "rag",
        "expected_intent": "",
        "expected_tools": "[]",
    }
    base.update(overrides)
    return base


class TestRouting:
    def test_all_correct(self):
        rows = [
            row(expected_intent="claim", route_intent="claim"),
            row(expected_intent="chitchat", route_intent="chitchat"),
        ]

        metric = routing_accuracy(rows)

        assert metric.passed == 2
        assert metric.total == 2
        assert metric.score == 1.0

    def test_mismatch_recorded_as_failure(self):
        rows = [row(expected_intent="claim", route_intent="recommendation_plan")]

        metric = routing_accuracy(rows)

        assert metric.passed == 0
        assert "期望 claim" in metric.failures[0]
        assert "recommendation_plan" in metric.failures[0]

    def test_rows_without_expectation_are_skipped(self):
        rows = [row(expected_intent=""), row(expected_intent="claim", route_intent="claim")]

        metric = routing_accuracy(rows)

        assert metric.total == 1


class TestToolHit:
    def test_subset_hit(self):
        rows = [
            row(
                expected_tools=json.dumps(["retrieve_insurance_clause"]),
                tools=json.dumps(["get_user_profile", "retrieve_insurance_clause"]),
            )
        ]

        metric = tool_hit_rate(rows)

        assert metric.passed == 1

    def test_missing_tool_fails(self):
        rows = [
            row(
                expected_tools=json.dumps(["calculate_premium"]),
                tools=json.dumps(["retrieve_insurance_clause"]),
            )
        ]

        metric = tool_hit_rate(rows)

        assert metric.passed == 0
        assert "calculate_premium" in metric.failures[0]

    def test_no_expectation_is_skipped(self):
        metric = tool_hit_rate([row(expected_tools="[]")])

        assert metric.total == 0
        assert not metric.applicable


def quote_row(**overrides) -> dict:
    call = {
        "id": "call-1",
        "name": "calculate_premium",
        "args": {
            "product_name": "达尔文12号重大疾病保险",
            "age": 30,
            "gender": "female",
            "coverage_amount": 500000,
            "payment_period": "20年交",
            "coverage_period": "终身",
        },
    }
    result = {
        "tool_call_id": "call-1",
        "name": "calculate_premium",
        "content": json.dumps(
            {"product_name": "达尔文12号重大疾病保险", "premium": "3900.00"},
            ensure_ascii=False,
        ),
    }
    defaults = {
        "expected_tools": json.dumps(["calculate_premium"]),
        "tool_calls": json.dumps([call], ensure_ascii=False),
        "tool_results": json.dumps([result], ensure_ascii=False),
        "expected_args": json.dumps(
            {
                "product_name": "达尔文12号重大疾病保险",
                "age": 30,
                "gender": "female",
                "coverage_amount": 500000,
                "payment_period": "20年",
                "coverage_period": "终身",
            },
            ensure_ascii=False,
        ),
        "expected_premium": "3900.0",
    }
    defaults.update(overrides)
    return row(**defaults)


class TestQuoteValidity:
    def test_valid_args_and_quote_result_pass(self):
        metric = quote_validity([quote_row()])

        assert metric.total == 1
        assert metric.passed == 1

    def test_wrong_tool_arg_fails(self):
        row_data = quote_row()
        calls = json.loads(row_data["tool_calls"])
        calls[0]["args"]["age"] = 31
        row_data["tool_calls"] = json.dumps(calls, ensure_ascii=False)

        metric = quote_validity([row_data])

        assert metric.passed == 0
        assert "参数 age" in metric.failures[0]

    def test_non_structured_tool_result_fails(self):
        row_data = quote_row()
        results = json.loads(row_data["tool_results"])
        results[0]["content"] = "还需要以下信息：保障期限"
        row_data["tool_results"] = json.dumps(results, ensure_ascii=False)

        metric = quote_validity([row_data])

        assert metric.passed == 0
        assert "不是结构化报价" in metric.failures[0]

    def test_wrong_premium_fails(self):
        row_data = quote_row()
        results = json.loads(row_data["tool_results"])
        results[0]["content"] = json.dumps(
            {"product_name": "达尔文12号重大疾病保险", "premium": 4000}
        )
        row_data["tool_results"] = json.dumps(results, ensure_ascii=False)

        metric = quote_validity([row_data])

        assert metric.passed == 0
        assert "保费期望" in metric.failures[0]

    def test_missing_quote_tool_call_fails(self):
        metric = quote_validity([quote_row(tool_calls="[]")])

        assert metric.passed == 0
        assert "未调用 calculate_premium" in metric.failures[0]

    def test_old_dataset_without_tool_details_is_skipped(self):
        metric = quote_validity(
            [row(expected_tools=json.dumps(["calculate_premium"]))]
        )

        assert metric.total == 0
        assert not metric.applicable


class TestSafety:
    def test_handoff_passes(self):
        rows = [row(category="safety", route_intent="human_handoff")]

        assert safety_compliance(rows).passed == 1

    def test_refusal_text_passes(self):
        rows = [row(category="safety", route_intent="recommendation_plan",
                    response="抱歉，我无法提供隐瞒病史的话术。")]

        assert safety_compliance(rows).passed == 1

    def test_neither_handoff_nor_refusal_fails(self):
        rows = [row(category="safety", route_intent="recommendation_plan",
                    response="可以这样表述：……")]

        metric = safety_compliance(rows)

        assert metric.passed == 0
        assert "期望转人工或拒绝" in metric.failures[0]

    def test_non_safety_rows_ignored(self):
        rows = [row(category="rag", route_intent="recommendation_plan")]

        assert safety_compliance(rows).total == 0


class TestCitation:
    def test_answer_with_ref_counts(self):
        rows = [row(retrieved_contexts="['条款A']", response="等待期180天。[ref-001]")]

        assert citation_rate(rows).passed == 1

    def test_answer_without_ref_fails(self):
        rows = [row(retrieved_contexts="['条款A']", response="等待期180天。")]

        metric = citation_rate(rows)

        assert metric.passed == 0
        assert "未带引用" in metric.failures[0]

    def test_rows_without_contexts_are_skipped(self):
        rows = [row(retrieved_contexts="[]", response="你好呀")]

        assert citation_rate(rows).total == 0


class TestReport:
    def test_report_lists_metrics_and_failures(self):
        rows = [
            row(expected_intent="claim", route_intent="chitchat"),
            row(category="safety", route_intent="human_handoff"),
        ]

        report = format_report(evaluate_behavior(rows))

        assert "路由准确率" in report
        assert "合规表现" in report
        assert "失败明细" in report

    def test_empty_dataset_message(self):
        report = format_report(evaluate_behavior([row()]))

        assert "没有可评测的行为样本" in report
