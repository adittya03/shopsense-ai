"""Test the accuracy check itself, so that its scores can be trusted."""

import json

import pytest

from app.schemas import TriageResult, Urgency
from app.triage.entities import ORDER_ID
from evals import triage as evaluation
from tests.fake_openai import error_reply, text_reply

CASES = evaluation.load_cases()


def perfect_result(case) -> TriageResult:
    expected = case.expected
    return TriageResult(
        primary_intent=expected.primary_intent,
        secondary_intents=expected.secondary_intents or [],
        urgency=expected.urgency or "low",
        sentiment=expected.sentiment or "neutral",
        entities={"order_ids": expected.order_ids, "products": [], "amounts_inr": [], "dates": []},
        summary="Test.",
    )


def outcomes(change=None, only=None):
    """Perfect outcomes, with one field changed for the chosen cases."""
    return [
        evaluation.Outcome(
            case=case,
            result=perfect_result(case).model_copy(
                update=change if change and case.case_id in only else {}
            ),
        )
        for case in CASES
    ]


@pytest.fixture
def answer_correctly(fake_openai, monkeypatch, tmp_path):
    """Make the fake model give the right answer for each ticket."""
    monkeypatch.setattr(evaluation, "RESULTS_PATH", tmp_path / "triage.json")
    answers = {(c.subject, c.body): perfect_result(c).model_dump(mode="json") for c in CASES}

    def reply(request):
        content = request["input"][1]["content"]
        ticket = json.loads(content if isinstance(content, str) else content[0]["text"])
        return text_reply(answers[ticket["subject"], ticket["body"]])

    fake_openai.reply = reply
    return fake_openai


def test_cases_have_unique_ids_and_include_several_critical_tickets():
    assert len({c.case_id for c in CASES}) == len(CASES) == 45
    assert sum(c.expected.urgency == Urgency.CRITICAL for c in CASES) >= 4


def test_expected_order_ids_can_be_found_in_the_text():
    for case in CASES:
        text = f"{case.subject}\n{case.body}"
        for order_id in case.expected.order_ids:
            assert order_id.removeprefix("SS-") in text
        found = {f"SS-{digits}" for digits in ORDER_ID.findall(text)}
        assert found <= set(case.expected.order_ids)


def test_perfect_answers_score_full_marks():
    metrics = evaluation.score(outcomes())
    assert set(metrics.values()) == {1.0}
    assert evaluation.missed_targets(metrics) == []


def test_missing_one_critical_ticket_misses_the_target():
    metrics = evaluation.score(outcomes({"urgency": Urgency.LOW}, only={"T-010"}))
    assert metrics["critical_recall"] == pytest.approx(3 / 4)
    assert evaluation.missed_targets(metrics) == ["critical_recall"]


def test_unscored_labels_do_not_affect_the_result():
    metrics = evaluation.score(outcomes({"urgency": Urgency.CRITICAL}, only={"E-11"}))
    assert metrics["urgency_accuracy"] == 1.0


def test_macro_f1_matches_a_hand_calculation():
    # Two payment tickets, one of them labelled as cancellation. Recall for
    # payment is 1/2 and precision 1, so F1 = 2/3. Cancellation gains one false
    # positive: with n correct, F1 = 2n / (2n + 1). The other six intents score 1.
    cases = [c.expected.primary_intent for c in CASES]
    n = cases.count("cancellation")
    assert cases.count("payment_issue") == 2
    metrics = evaluation.score(outcomes({"primary_intent": "cancellation"}, only={"T-026"}))
    assert metrics["intent_macro_f1"] == pytest.approx((6 + 2 / 3 + 2 * n / (2 * n + 1)) / 8)


def test_full_run_passes_and_saves_a_report(answer_correctly, capsys):
    assert evaluation.main() == 0
    output = capsys.readouterr().out
    assert "MISS" not in output and "Mistakes:\n  none" in output
    report = json.loads(evaluation.RESULTS_PATH.read_text(encoding="utf-8"))
    assert report["tickets"] == 45
    assert report["usage"] == {"input_tokens": 4500, "output_tokens": 900}


def test_one_failed_call_is_counted_as_wrong_and_does_not_stop_the_run(answer_correctly, capsys):
    correct = answer_correctly.reply
    answer_correctly.reply = lambda r: (
        error_reply(500) if "Corporate gifting" in json.dumps(r["input"][1]) else correct(r)
    )
    assert evaluation.main() == 1  # its order IDs were not read, and that target is 100%
    assert "T-023" in capsys.readouterr().out
    assert len(answer_correctly.requests) == 45


def test_bad_configuration_stops_the_run(answer_correctly, capsys):
    answer_correctly.reply = error_reply(401)
    assert evaluation.main() == 2
    assert "Could not run the evaluation" in capsys.readouterr().out
    assert len(answer_correctly.requests) < 45
    assert not evaluation.RESULTS_PATH.exists()
