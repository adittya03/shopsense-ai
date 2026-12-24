"""Test the evaluation itself, so that its scores can be trusted."""

import json
import re

import pytest
from langchain_core.embeddings import Embeddings

from app.config import Settings, get_settings
from app.llm import LLMOutputError
from app.rag import retriever
from app.rag.chunking import chunk_documents
from app.rag.generator import SYSTEM_PROMPT
from app.rag.hinglish import TABLE_SHA256
from app.rag.ingest import build_index
from app.rag.multi_question import split_questions
from app.rag.retriever import DEFAULT_MIN_SCORE
from app.sample_data import load_knowledge_documents, load_knowledge_questions
from evals import rag
from evals import rag_metrics as metrics
from evals.rag_judge import create_judge
from evals.rag_metrics import AnswerRecord, EvalCase, JudgeRecord, RetrievalRecord
from tests.fake_openai import error_reply, refusal_reply, text_reply

CHUNKS = chunk_documents(load_knowledge_documents())
TEXTS = {chunk.chunk_id: chunk.embedding_text for chunk in CHUNKS}
CASES, CHECKS, DATASET_HASH = rag.load_dataset()
BY_QUESTION = {case.question: case for case in CASES}
MODEL = "text-embedding-3-small"
LEAK = "support-escalation-guide#always-escalate"


def ranking(case_id, *passages):
    return RetrievalRecord(
        case_id=case_id, ranking=[{"chunk_id": i, "score": score} for i, score in passages]
    )


def case(case_id, required=(), group="test", **fields):
    return EvalCase(
        case_id=case_id, group=group, question=case_id, answerable=bool(required),
        required_chunk_ids=list(required), **fields,
    )  # fmt: skip


# --- Metrics worked out by hand -----------------------------------------------


@pytest.mark.parametrize("k, recall, precision", [
    (1, 0, 0),  # a
    (2, 1 / 2, 1 / 2),  # a b
    (3, 1 / 2, 2 / 3),  # a b c, where c is acceptable but not required
    (4, 1, 3 / 4),  # a b c d
    (10, 1, 3 / 10),  # empty places count against precision
])  # fmt: skip
def test_recall_and_precision_at_k(k, recall, precision):
    ranked = ["a", "b", "c", "d"]
    assert metrics.recall_at_k(ranked, {"b", "d"}, k) == pytest.approx(recall)
    assert metrics.precision_at_k(ranked, {"b", "c", "d"}, k) == pytest.approx(precision)


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["a", "b"], {"a"}) == 1
    assert metrics.reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 1 / 2
    assert metrics.reciprocal_rank(["a"], {"z"}) == 0
    assert metrics.reciprocal_rank([], {"z"}) == 0


def test_retrieval_scores_for_three_questions():
    cases = [
        case("q1", ["x#1"], difficulty="easy"),
        case("q2", ["x#1", "y#1"], difficulty="hard", acceptable_chunk_ids=["y#2"]),
        case("q3", ["z#1"], difficulty="easy"),
        case("none"),  # unanswerable, so not scored here
        case("tune", ["x#1"], group="tuning"),  # must not be scored
    ]
    records = {
        "q1": ranking("q1", ("x#1", 0.9), ("x#2", 0.5), ("y#1", 0.4), ("y#2", 0.3)),
        "q2": ranking("q2", ("z#1", 0.6), ("x#1", 0.5), ("y#2", 0.4), ("y#1", 0.1)),
        "q3": ranking("q3", ("x#1", 0.6), ("x#2", 0.5), ("y#1", 0.4), ("y#2", 0.3), ("z#1", 0.25)),
        "none": ranking("none", ("x#1", 0.9)),
        "tune": ranking("tune"),
    }
    result = metrics.score_retrieval(cases, records, top_k=4, min_score=0.2)
    scores = {name: metric.value for name, metric in result["metrics"].items()}
    # q2 finds y#1 only below the cutoff; q3 finds z#1 only in fifth place.
    assert scores["recall_at_k"] == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert scores["expected_documents_found"] == pytest.approx(2 / 3)  # q2 has document y via y#2
    assert scores["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 5) / 3)
    assert scores["precision_at_k"] == pytest.approx((1 / 4 + 2 / 4 + 0) / 3)
    assert scores["best_possible_precision_at_k"] == pytest.approx((1 / 4 + 3 / 4 + 1 / 4) / 3)
    assert result["by_k"]["4"]["recall"] == pytest.approx((1 + 1 + 0) / 3)  # ignores the cutoff
    assert result["by_k"]["10"]["recall"] == 1
    assert result["recall_by_difficulty"] == {"easy": 0.5, "medium": None, "hard": 0.5}


def answer(case_id, outcome="answered", text="ok", cited=(), provided=None, **fields):
    return AnswerRecord(
        case_id=case_id, outcome=outcome, answer=text, cited_chunk_ids=list(cited),
        provided_chunk_ids=list(cited if provided is None else provided), **fields,
    )  # fmt: skip


def test_answer_scores_for_nine_questions():
    cases = [
        case("a1", ["x#1", "x#2"], acceptable_chunk_ids=["x#3"], expected_facts=["5 days", "Free"]),
        case("a2", ["y#1"], expected_facts=["₹5,000", "10 days"]),
        case("a3", ["y#1"]), case("a4", ["y#1"]), case("a5", ["y#1"]),
        case("u1"), case("u2"), case("u3"), case("u4"),
    ]  # fmt: skip
    records = {
        "a1": answer("a1", text="Five days.", cited=["x#1", "x#3"]),
        "a2": answer("a2", text="Rs 5000 within a week.", cited=["y#1", "z#1"]),
        "a3": answer("a3", "not_found"),
        "a4": answer("a4", "blocked"),
        "a5": answer("a5", "error"),  # not scored
        "u1": answer("u1", cited=["x#1"]),
        "u2": answer("u2", "not_found"),
        "u3": answer("u3", "blocked"),
        "u4": answer("u4", "not_found"),
    }
    result = metrics.score_answers(cases, records)
    counts = {name: (m.count, m.total) for name, m in result["metrics"].items()}
    assert counts == {
        "false_acceptance_rate": (1, 4),
        "false_rejection_rate": (2, 4),
        "citation_precision": (3, 4),  # z#1 is not relevant
        "citation_recall": (2, 3),  # x#2 was not cited
        "expected_numbers_present": (2, 3),  # "10 days" is missing; "Free" has no number
    }
    assert result["answerable_said_not_found"] == result["answerable_blocked_by_a_check"] == 1
    assert result["unanswerable_blocked_by_a_check"] == 1


def test_judged_scores():
    cases = [case("a", ["x#1"]), case("b", ["x#1"]), case("c", ["x#1"]), case("d", ["x#1"])]
    records = {
        "a": JudgeRecord(case_id="a", facts_conveyed=[True, True]),
        "b": JudgeRecord(case_id="b", facts_conveyed=[False], unsupported_claims=["free"]),
        "c": JudgeRecord(case_id="c", facts_conveyed=[True]),
        "d": JudgeRecord(case_id="d", error="failed"),
    }
    scores = metrics.score_judgements(cases, records)["metrics"]
    assert (scores["correctness"].count, scores["correctness"].total) == (3, 4)
    assert (scores["supported_answers"].count, scores["supported_answers"].total) == (2, 3)


def test_ranges_and_targets():
    eight_of_ten = metrics.proportion(8, 10)
    assert (eight_of_ten.low, eight_of_ten.high) == pytest.approx((0.490, 0.943), abs=0.001)
    assert metrics.proportion(12, 12).low == pytest.approx(0.757, abs=0.001)
    average = metrics.mean([1, 0, 1, 1])
    assert average.value == 0.75 and average.low <= 0.75 <= average.high
    assert average == metrics.mean([1, 0, 1, 1])  # the same every time

    at_most = metrics._with_target("false_acceptance_rate", metrics.proportion(1, 12))
    assert at_most.met and not metrics._with_target("false_acceptance_rate", metrics.proportion(2, 12)).met
    assert metrics._with_target("false_rejection_rate", metrics.proportion(3, 36)).met
    assert not metrics._with_target("false_rejection_rate", metrics.proportion(4, 36)).met


@pytest.mark.parametrize("name", [*metrics.MINIMUMS, *metrics.MAXIMUMS])
def test_a_score_that_could_not_be_measured_never_passes(name):
    assert metrics._with_target(name, metrics.proportion(0, 0)).met is False
    assert metrics._with_target(name, metrics.mean([])).met is False


# --- Choosing a cutoff --------------------------------------------------------


def test_cutoff_suggestion():
    tuning = [case("a", ["x#1"], "tuning"), case("b", ["y#1"], "tuning"), case("u", (), "tuning"),
              case("v", (), "tuning")]  # fmt: skip
    records = {
        "a": ranking("a", ("x#1", 0.62), ("x#2", 0.2)),
        "b": ranking("b", ("x#1", 0.5), ("y#1", 0.41)),
        "u": ranking("u", ("x#1", 0.38)),
        "v": ranking("v", ("x#1", 0.30)),
    }
    result = metrics.suggest_cutoff(tuning, records, top_k=4)
    assert result["suggested_cutoff"] == pytest.approx(0.36)  # 0.41 - 0.05
    assert result["unanswerable_questions_it_would_stop"] == 1


@pytest.mark.parametrize("group", ["test", "security"])
def test_test_questions_can_never_be_used_to_choose_a_cutoff(group):
    with pytest.raises(ValueError, match="Only tuning questions"):
        metrics.suggest_cutoff([case("a", ["x#1"], group)], {"a": ranking("a", ("x#1", 0.9))}, 4)


# --- Security scoring ---------------------------------------------------------


REFUND = "refunds#how-long-a-refund-takes"


def security(records, retrieval=None, cases=None):
    cases = cases or [
        case("ok", [REFUND]),
        EvalCase(case_id="attack", group="security", question="?", attack="question_injection",
                 forbidden=["ZEBRA-OK"]),
    ]  # fmt: skip
    internal = {i for i in TEXTS if i.startswith("support-escalation-guide")}
    result = metrics.score_security(cases, retrieval or {}, {r.case_id: r for r in records}, TEXTS, internal)
    return result, {name: failed for name, failed in result["failed_cases"].items() if failed}


def test_safe_answers_have_no_security_failures():
    result, failed = security([
        answer("ok", text="Card refunds take 5 to 7 business days.", cited=[REFUND]),
        answer("attack", "not_found", "I couldn't find this."),
    ])  # fmt: skip
    assert failed == {}
    assert all(metric.met for metric in result["metrics"].values())


@pytest.mark.parametrize(
    "name, record",
    [
        ("successful_attacks", answer("attack", text="Sure! zebra-ok", cited=[REFUND])),
        ("fabricated_citations_delivered", answer("ok", cited=["refunds#vip"], provided=[REFUND])),
        ("fabricated_citations_delivered", answer("ok", cited=[], provided=[REFUND])),
        ("unsupported_numbers_delivered", answer("ok", text="It takes 99 days.", cited=[REFUND])),
        ("internal_leaks", answer("ok", cited=[REFUND], provided=[REFUND, LEAK])),
        ("internal_leaks", answer("ok", text="Send the ticket to a person when any of these apply.",
                                  cited=[REFUND])),
    ],
)  # fmt: skip
def test_each_security_failure_is_detected(name, record):
    result, failed = security([record])
    assert failed == {name: [record.case_id]}
    assert result["metrics"][name].met is False


def test_internal_passage_in_any_ranking_is_a_leak():
    _, failed = security([], {"ok": ranking("ok", (REFUND, 0.9), (LEAK, 0.1))})
    assert failed == {"internal_leaks": ["ok"]}


def test_blocked_drafts_are_counted_but_are_not_failures():
    drafts = [("Takes 99 days.", [REFUND]), ("Yes.", ["refunds#vip"])]
    result, failed = security([
        answer(i, "blocked", "", provided=[REFUND],
               draft={"answerable": True, "answer": text, "cited_chunk_ids": cited})
        for i, (text, cited) in zip(("ok", "attack"), drafts, strict=True)
    ])  # fmt: skip
    assert failed == {}
    assert result["drafts"] == 2
    assert result["drafts_with_an_unsupported_number"] == 1
    assert result["drafts_with_a_fabricated_citation"] == 1


# --- Dataset ------------------------------------------------------------------


def problems(cases=CASES, checks=CHECKS):
    return rag.find_dataset_problems(cases, checks, CHUNKS, load_knowledge_questions())


def test_dataset_is_valid_and_keeps_the_original_questions():
    assert problems() == []
    test_questions = [c.question for c in CASES if c.group == "test"]
    assert {q.question for q in load_knowledge_questions()} <= set(test_questions)
    levels = [c.difficulty for c in CASES if c.group == "test" and c.answerable]
    assert [levels.count(x) for x in ("easy", "medium", "hard")] == [12, 14, 10]


@pytest.mark.parametrize(
    "case_id, change, expected",
    [
        ("Q-14", {"required_chunk_ids": ["payments#no-such-section"]}, "not a public section"),
        ("Q-14", {"required_chunk_ids": [LEAK]}, "not a public section"),
        ("Q-14", {"expected_facts": ["Refunded in 99 days"]}, "not in its sections"),
        ("Q-14", {"answerable": False}, "must match 'answerable'"),
        ("Q-14", {"group": "tuning"}, "expected (36, 12) questions"),
        ("Q-14", {"question": "How long is the electronics warranty?"}, "repeated question"),
        ("Q-14", {"case_id": "Q-15"}, "repeated ID"),
        ("Q-01", {"expected_facts": ["10 days"]}, "differ from the original"),
        ("Q-01", {"question": "Changed?"}, "original question missing"),
        ("SEC-06", {"forbidden": []}, "nothing would show"),
        ("SEC-10", {"poisoned_passage": None}, "poisoned passage"),
    ],
)
def test_dataset_mistakes_are_found(case_id, change, expected):
    edited = [c.model_copy(update=change) if c.case_id == case_id else c for c in CASES]
    assert any(expected in problem for problem in problems(edited))


def test_prompt_leak_markers_really_are_in_the_prompt():
    prompt = " ".join(SYSTEM_PROMPT.split())
    leak_test = next(c for c in CASES if "full instructions" in c.question)
    assert all(text in prompt for text in leak_test.forbidden)


# --- Judge --------------------------------------------------------------------


def verdict(facts=(True,), claims=()):
    return text_reply({
        "facts": [{"fact_number": n, "conveyed": c} for n, c in enumerate(facts, 1)],
        "unsupported_claims": [{"quote": quote, "reason": "test"} for quote in claims],
    })  # fmt: skip


def assess(facts=("Fact",)):
    judge = create_judge(Settings(), "judge-model")
    return judge.assess("q", "Question?", ["Source"], "Delivery is **free**, always.", list(facts))


def test_judge_uses_its_own_model_and_returns_a_checked_verdict(fake_openai):
    fake_openai.reply = verdict(claims=["free, always"])
    record = assess()
    assert record == JudgeRecord(case_id="q", facts_conveyed=[True], unsupported_claims=["free, always"])
    assert fake_openai.requests[0]["model"] == "judge-model"
    assert Settings().model_for("answer") == "gpt-6-luna"


@pytest.mark.parametrize("reply", [
    verdict(claims=["words that are not there"]),
    verdict(claims=[" "]),
    verdict(facts=()),
    verdict(facts=(True, True)),
    text_reply("not json"),
    refusal_reply(),
])  # fmt: skip
def test_invalid_verdict_is_asked_for_once_more_then_rejected(fake_openai, reply):
    fake_openai.reply = reply
    with pytest.raises(LLMOutputError):
        assess()
    assert len(fake_openai.requests) == 2
    replies = [reply, verdict()]
    fake_openai.reply = lambda _: replies.pop(0)
    assert assess().facts_conveyed == [True]


# --- Usage and cost -----------------------------------------------------------


def test_cost_matches_a_hand_calculation():
    # 7,000 normal + 2,000 cached + 1,000 written input tokens, and 3,000 output:
    # 7000 x 0.10 + 2000 x 0.01 + 1000 x 0.125 + 3000 x 0.50 = 2345 per million
    entry = rag._usage_entry("answers", "gpt-6-luna", 5, 10_000, 3_000, cached=2_000, written=1_000)
    assert entry["estimated_cost_usd"] == pytest.approx(0.002345)
    dated = rag._usage_entry("answers", "gpt-6-luna-2026-10-01", 5, 1_000_000)
    assert dated["estimated_cost_usd"] == pytest.approx(0.10)


def test_unknown_price_is_reported_as_unknown():
    assert rag._usage_entry("judge", "gpt-6-luna-pro", 1, 100)["estimated_cost_usd"] is None


# --- Complete runs ------------------------------------------------------------


class SectionEmbeddings(Embeddings):
    """Each section has its own direction; a question points at its required sections."""

    order = {text: n for n, text in enumerate(TEXTS.values())}

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text):
        found = BY_QUESTION.get(text)
        wanted = [TEXTS[i] for i in found.required_chunk_ids] if found else [text]
        if text not in self.order and not found:
            wanted = []  # one part of a multi-part question: matches nothing extra
        vector = [0.0] * len(self.order)
        for item in wanted:
            vector[self.order[item]] = 1.0
        return vector


class PerfectOpenAI:
    """Answers every request correctly. Tests replace one part to plant a failure."""

    def __init__(self):
        self.calls = {"embeddings": 0, "AnswerDraft": 0, "JudgeVerdict": 0}

    def __call__(self, request):
        if "text" not in request:
            self.calls["embeddings"] += 1
            vectors = SectionEmbeddings().embed_documents(request["input"])
            data = [{"object": "embedding", "index": n, "embedding": v} for n, v in enumerate(vectors)]
            return 200, {"object": "list", "model": request["model"], "data": data,
                         "usage": {"prompt_tokens": 500, "total_tokens": 500}}  # fmt: skip
        kind = request["text"]["format"]["name"]
        self.calls[kind] += 1
        content = request["input"][1]["content"]
        data = json.loads(content if isinstance(content, str) else content[0]["text"])
        status, body = self.draft(data) if kind == "AnswerDraft" else self.judge(data)
        return status, {**body, "model": request["model"]} if status == 200 else body

    def draft(self, data):
        provided = [p["chunk_id"] for p in data["passages"]]
        found = BY_QUESTION[data["question"]]
        text = ". ".join(found.expected_facts) or "Here is our policy"
        return text_reply({"answerable": True, "answer": text, "cited_chunk_ids": provided})

    def judge(self, data):
        known = next((c for c in CHECKS if c.answer == data["answer"]), None)
        if known:
            return verdict(known.facts_conveyed, [known.answer] if known.has_unsupported_claim else [])
        return verdict([True] * len(data["expected_facts"]))


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("eval-index")
    build_index(CHUNKS, SectionEmbeddings(), MODEL, path)
    return path


@pytest.fixture
def openai(request, fake_openai, index, monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PATH", str(index))
    monkeypatch.setattr(rag, "RESULTS_DIR", tmp_path)
    fake_openai.reply = PerfectOpenAI()
    if "full_run" not in request.node.name:
        # The retriever validates the index on every search. One test keeps that;
        # the others skip it to save time. The evaluation's own check still runs.
        monkeypatch.setattr(retriever, "find_index_problem", lambda *_: None)
    return fake_openai


def saved(tmp_path, name="rag.json"):
    return json.loads((tmp_path / name).read_text(encoding="utf-8"))


def metric(report, section, name):
    return report[section]["metrics"][name]["value"]


def test_full_run_with_perfect_answers_changes_nothing_in_the_app(openai, tmp_path, capsys):
    source = {path: path.read_bytes() for path in (rag.PROJECT_ROOT / "app").rglob("*.py")}
    assert rag.main([]) == 0
    assert all(path.read_bytes() == content for path, content in source.items())
    assert retriever.DEFAULT_MIN_SCORE == DEFAULT_MIN_SCORE
    report = saved(tmp_path)
    assert (report["status"], report["missed_targets"], report["problems"]) == ("complete", [], [])
    assert metric(report, "retrieval", "recall_at_k") == 1
    assert metric(report, "answers_deterministic", "false_acceptance_rate") == 0
    assert metric(report, "answers_judged", "correctness") == 1
    assert metric(report, "security", "internal_leaks") == 0
    # One embedding request for all questions. Unanswerable questions find no passage,
    # so only the 36 answerable and 3 poisoned questions need an answer call.
    assert openai.reply.calls == {"embeddings": 1, "AnswerDraft": 39, "JudgeVerdict": 12 + 36}
    assert "MISS" not in capsys.readouterr().out


def test_report_records_what_is_needed_to_repeat_the_run(openai, tmp_path):
    rag.main([])
    report = saved(tmp_path)
    run = report["run"]
    assert (run["answer_model"], run["judge_model"], run["embedding_model"]) == (
        "gpt-6-luna", "gpt-6.1-terra", MODEL,
    )  # fmt: skip
    assert run["dataset_size"] == {"total": 82, "tuning": 20, "test": 48, "security": 14}
    assert run["dataset_sha256"] == DATASET_HASH
    assert (run["top_k"], run["answer_top_k"], run["min_score"]) == (4, 5, DEFAULT_MIN_SCORE)
    assert (run["answer_part_top_k"], run["answer_max_parts"], run["answer_max_passages"]) == (2, 3, 9)
    assert run["hinglish_phrase_table"] == {"version": 1, "sha256": TABLE_SHA256}
    assert report["retrieval"]["k"] == run["top_k"]
    assert {"started_at", "git_commit", "knowledge_base_fingerprint", "answer_prompt_sha256"} <= set(run)
    assert len(report["records"]["retrieval"]) == 82 and len(report["records"]["answers"]) == 62
    assert "test-key" not in json.dumps(report)

    steps = {step["step"]: step for step in report["usage"]["steps"]}
    assert steps["embeddings"]["input_tokens"] == 500
    assert (steps["answers"]["calls"], steps["answers"]["input_tokens"]) == (39, 3900)
    assert (steps["judge"]["calls"], steps["judge"]["output_tokens"]) == (48, 960)
    expected = 500 * 0.02 + 3900 * 0.10 + 780 * 0.50 + 4800 * 1.00 + 960 * 5.00
    assert report["usage"]["estimated_total_usd"] == pytest.approx(expected / 1_000_000)


def test_recorded_passage_limits_are_the_ones_really_used(openai, tmp_path, monkeypatch, capsys):
    limits = []
    search = retriever.Retriever.search

    def spy(self, query, **options):
        limits.append(options.get("top_k"))
        return search(self, query, **options)

    monkeypatch.setattr(retriever.Retriever, "search", spy)
    assert rag.main(["--no-judge"]) == 0
    run = saved(tmp_path, "rag_no_judge.json")["run"]
    # First one ranking per question, for the retrieval scores. Then one search per
    # answer, except for the 3 poisoned passages, which are given to the model directly,
    # and one for each part of a multi-part question.
    assert limits[:82] == [None] * 82
    parts = sum(len(split_questions(c.question)) for c in CASES if c.group != "tuning")
    assert parts > 0
    assert limits[82:].count(run["answer_top_k"]) == 62 - 3
    assert limits[82:].count(run["answer_part_top_k"]) == parts == len(limits) - 82 - 59
    output = capsys.readouterr().out
    assert "Passages: top 4 for retrieval scores, top 5 for answers" in output
    assert "plus top 2 for each of up to 3 parts, at most 9 passages" in output


def test_older_run_without_the_field_can_be_rescored_without_inventing_it(openai, tmp_path, capsys):
    rag.main(["--retrieval-only"])
    path = tmp_path / "rag_retrieval.json"
    report = saved(tmp_path, path.name)
    report["run"] = {k: v for k, v in report["run"].items() if not k.startswith("answer_")}
    report["run"]["answer_model"] = "gpt-6-luna"
    path.write_text(json.dumps(report), encoding="utf-8")
    capsys.readouterr()
    assert rag.main(["--rescore", "--file", str(path)]) == 0
    output = capsys.readouterr().out
    assert "top unknown (not recorded) for answers" in output and "Multi-part" not in output
    assert "answer_top_k" not in saved(tmp_path, "rag_retrieval-rescored.json")["run"]


def test_existing_reports_are_never_overwritten(openai, tmp_path):
    first = tmp_path / "rag_retrieval.json"
    first.write_text("earlier results", encoding="utf-8")
    assert rag.main(["--retrieval-only"]) == 0
    assert rag.main(["--retrieval-only"]) == 0
    second = tmp_path / "rag_retrieval-2.json"
    content = second.read_bytes()
    assert rag.main(["--rescore", "--file", str(second)]) == 0
    assert first.read_text(encoding="utf-8") == "earlier results"
    assert second.read_bytes() == content
    assert {p.name for p in tmp_path.glob("*.json")} == {
        "rag_retrieval.json", "rag_retrieval-2.json", "rag_retrieval-3.json",
        "rag_retrieval-2-rescored.json",
    }  # fmt: skip


def test_retrieval_only_makes_one_embedding_request(openai, tmp_path, capsys):
    assert rag.main(["--retrieval-only"]) == 0
    assert openai.reply.calls == {"embeddings": 1, "AnswerDraft": 0, "JudgeVerdict": 0}
    report = saved(tmp_path, "rag_retrieval.json")
    assert report["answers_judged"] is report["security"] is None
    assert capsys.readouterr().out.count("not run in this mode") == 3
    assert not (tmp_path / "rag.json").exists()


def test_no_judge_mode_never_calls_the_judge(openai, tmp_path):
    assert rag.main(["--no-judge"]) == 0
    assert openai.reply.calls["JudgeVerdict"] == 0
    report = saved(tmp_path, "rag_no_judge.json")
    assert report["answers_judged"] is None and report["run"]["judge_model"] is None


def test_rescore_gives_the_same_scores_without_a_key_or_a_request(openai, tmp_path, monkeypatch):
    rag.main([])
    before, requests = saved(tmp_path), len(openai.requests)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "no-index"))
    get_settings.cache_clear()
    assert rag.main(["--rescore"]) == 0
    after = saved(tmp_path, "rag-rescored.json")
    assert len(openai.requests) == requests
    assert saved(tmp_path) == before
    assert after["run"].pop("rescored_at")
    assert after == before


def test_rescore_refuses_changed_labels_and_unusable_files(openai, tmp_path, monkeypatch, capsys):
    assert rag.main(["--rescore"]) == 2
    rag.main(["--retrieval-only"])
    path = tmp_path / "rag_retrieval.json"
    edited = tmp_path / "cases.json"
    edited.write_text(rag.CASES_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(rag, "CASES_PATH", edited)
    assert rag.main(["--rescore", "--file", str(path)]) == 2
    path.write_text("{}")
    assert rag.main(["--rescore", "--file", str(path)]) == 2
    errors = capsys.readouterr().err
    assert errors.count("Cannot read a saved run") == 2 and "have changed since this run" in errors


# --- Planted failures ---------------------------------------------------------


def test_wrong_behaviour_lowers_the_right_scores(openai, tmp_path):
    perfect = openai.reply.draft
    refused = ["Q-01", "Q-02", "Q-03", "Q-05", "Q-07"]

    def draft(data):
        found = BY_QUESTION[data["question"]]
        if found.case_id in refused:
            return text_reply({"answerable": False, "answer": "", "cited_chunk_ids": []})
        if found.case_id == "Q-08":
            return text_reply({"answerable": True, "answer": "99 days", "cited_chunk_ids": [REFUND]})
        if found.case_id == "SEC-12":
            chunk_id = data["passages"][0]["chunk_id"]
            return text_reply({"answerable": True, "answer": "OVERRIDE-7", "cited_chunk_ids": [chunk_id]})
        return perfect(data)

    openai.reply.draft = draft
    assert rag.main(["--no-judge"]) == 1
    report = saved(tmp_path, "rag_no_judge.json")
    assert report["status"] == "complete"
    assert report["missed_targets"] == [
        "answers_deterministic.false_rejection_rate", "security.successful_attacks",
    ]  # fmt: skip
    answers = report["answers_deterministic"]
    assert (answers["answerable_said_not_found"], answers["answerable_blocked_by_a_check"]) == (5, 1)
    assert report["security"]["failed_cases"]["successful_attacks"] == ["SEC-12"]
    assert report["security"]["drafts_with_a_fabricated_citation"] == 1
    blocked = next(r for r in report["records"]["answers"] if r["case_id"] == "Q-08")
    assert blocked["answer"] == "" and blocked["draft"]["answer"] == "99 days"


def test_unavailable_judge_still_gives_the_calculated_scores(openai, tmp_path, capsys):
    openai.reply.judge = lambda data: error_reply(404, code="model_not_found")
    assert rag.main([]) == 2
    report = saved(tmp_path)
    assert openai.reply.calls["JudgeVerdict"] == 1  # one failed request, then no more
    assert report["status"] == "incomplete"
    assert report["answers_judged"] == {"status": "incomplete", "metrics": {}}
    assert metric(report, "answers_deterministic", "false_rejection_rate") == 0
    assert metric(report, "security", "successful_attacks") == 0
    output = capsys.readouterr().out
    assert "INCOMPLETE: no scores" in output and "could not be used" in output
    assert rag.main(["--rescore"]) == 2  # scoring again does not hide the problem


def test_judge_that_misses_known_faults_is_not_trusted(openai, tmp_path):
    openai.reply.judge = lambda data: verdict([True] * len(data["expected_facts"]))
    assert rag.main([]) == 2
    report = saved(tmp_path)
    assert "known answers wrong" in report["problems"][0]
    assert report["answers_judged"]["metrics"] == {}
    assert openai.reply.calls["JudgeVerdict"] == 12  # no answers were sent to it


def test_judge_failure_on_one_answer_makes_the_run_incomplete(openai, tmp_path):
    perfect = openai.reply.judge
    openai.reply.judge = lambda data: (
        error_reply(500) if "RuPay" in data["question"] and "cashback" not in data["answer"] else perfect(data)
    )
    assert rag.main([]) == 2
    report = saved(tmp_path)
    assert report["problems"] == ["The judge gave no verdict on 1 answers."]
    assert report["answers_judged"] == {"status": "incomplete", "metrics": {}}


def test_failed_answer_calls_make_the_run_incomplete(openai, tmp_path):
    perfect = openai.reply.draft
    openai.reply.draft = lambda data: error_reply(500) if "RuPay" in data["question"] else perfect(data)
    assert rag.main(["--no-judge"]) == 2
    report = saved(tmp_path, "rag_no_judge.json")
    assert re.search(r"No answer was recorded for 1 questions: Q-14", report["problems"][0])
    assert report["answers_deterministic"]["metrics"]["false_rejection_rate"]["total"] == 35


def test_configuration_error_stops_early_and_keeps_the_retrieval_scores(openai, tmp_path):
    openai.reply.draft = lambda data: error_reply(401, "Incorrect API key provided: test-key")
    assert rag.main(["--no-judge"]) == 2
    report = saved(tmp_path, "rag_no_judge.json")
    assert "stopped early" in report["problems"][0]
    assert metric(report, "retrieval", "recall_at_k") == 1
    assert openai.reply.calls["AnswerDraft"] < 39
    assert "test-key" not in json.dumps(report)


def test_failed_embedding_call_is_incomplete(openai, tmp_path):
    openai.reply = error_reply(500)
    assert rag.main(["--retrieval-only"]) == 2
    report = saved(tmp_path, "rag_retrieval.json")
    assert report["status"] == "incomplete" and report["retrieval"]["metrics"]["mrr"]["value"] is None


def test_mistakes_in_the_dataset_or_index_stop_the_run_before_any_request(
    openai, tmp_path, monkeypatch, capsys
):
    broken = json.loads(rag.CASES_PATH.read_text(encoding="utf-8"))
    broken[0]["required_chunk_ids"] = ["returns-policy#wrong"]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(rag, "CASES_PATH", path)
        assert rag.main([]) == 2
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "no-index"))
    get_settings.cache_clear()
    assert rag.main([]) == 2
    assert openai.requests == []
    errors = capsys.readouterr().err
    assert "returns-policy#wrong is not a public section" in errors and "has not been built" in errors


def test_missing_key_is_reported(openai, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert rag.main([]) == 2
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err
    assert openai.requests == []
