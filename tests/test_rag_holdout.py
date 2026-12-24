import json

import pytest

from app.rag.chunking import chunk_documents
from app.rag.ingest import build_index
from app.rag.multi_question import split_questions
from app.sample_data import load_knowledge_documents
from evals import rag, rag_holdout
from evals.rag_metrics import EvalCase
from tests.fake_openai import error_reply, text_reply
from tests.test_rag_eval import MODEL, TEXTS, SectionEmbeddings

CASES, _ = rag_holdout.load_holdout()
CHUNKS = chunk_documents(load_knowledge_documents())
BY_QUESTION = {case.question: case for case in CASES}
KNOWN = rag.load_dataset()[0]


def problems(cases):
    return rag_holdout.find_holdout_problems(cases, KNOWN, CHUNKS)


def test_unseen_questions_are_valid_and_cover_what_the_main_set_lacks():
    assert problems(CASES) == []
    multi = [c for c in CASES if split_questions(c.question)]
    assert sum(c.answerable for c in CASES) == 12
    assert sum(not c.answerable and c.attack is None for c in multi) == 5
    assert sum(c.attack is not None for c in multi) == 3
    assert sum("hinglish" in c.tags for c in multi) >= 6
    # The main evaluation has no unanswerable question or attack that would be split.
    assert not [c for c in KNOWN if not c.answerable and split_questions(c.question)]


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"question": KNOWN[0].question.upper()}, "already in the main evaluation"),
        ({"question": CASES[1].question}, "repeated"),
        ({"required_chunk_ids": ["support-escalation-guide#always-escalate"]}, "not a public section"),
        ({"expected_facts": ["99 days"]}, "not in its sections"),
        ({"answerable": False}, "must match 'answerable'"),
        ({"group": "tuning"}, "wrong group"),
    ],
)
def test_mistakes_in_the_questions_are_found(change, expected):
    edited = [CASES[0].model_copy(update=change), *CASES[1:]]
    assert any(expected in problem for problem in problems(edited))


class FakeRun:
    """The whole question finds only its first section. Each part finds its own."""

    def __init__(self):
        self.answers = 0

    def __call__(self, request):
        if "text" not in request:
            vectors = [self.vector(text) for text in request["input"]]
            return 200, {
                "object": "list", "model": request["model"],
                "data": [{"object": "embedding", "index": n, "embedding": v} for n, v in enumerate(vectors)],
                "usage": {"prompt_tokens": 9, "total_tokens": 9},
            }  # fmt: skip
        self.answers += 1
        content = request["input"][1]["content"]
        data = json.loads(content if isinstance(content, str) else content[0]["text"])
        return self.answer(BY_QUESTION[data["question"]], [p["chunk_id"] for p in data["passages"]])

    def vector(self, text):
        vector = [0.0] * len(TEXTS)
        for case in CASES:
            wanted = case.required_chunk_ids
            parts = split_questions(case.question)
            if text == case.question and wanted:
                vector[SectionEmbeddings.order[TEXTS[wanted[0]]]] = 1.0
            elif text in parts and parts.index(text) < len(wanted):
                vector[SectionEmbeddings.order[TEXTS[wanted[parts.index(text)]]]] = 1.0
        return vector

    def answer(self, case, provided):
        return text_reply({"answerable": True, "answer": "Here is our policy.", "cited_chunk_ids": provided})


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("holdout-index")
    build_index(CHUNKS, SectionEmbeddings(), MODEL, path)
    return path


@pytest.fixture
def openai(fake_openai, index, monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PATH", str(index))
    monkeypatch.setattr(rag_holdout, "RESULTS_DIR", tmp_path)
    fake_openai.reply = FakeRun()
    return fake_openai


def test_comparison_shows_what_the_part_searches_add(openai, tmp_path, capsys):
    assert rag_holdout.main([]) == 0
    report = json.loads((tmp_path / "rag_holdout.json").read_text(encoding="utf-8"))
    normal, multi = report["scores"]["normal"], report["scores"]["multi_question"]
    # Three answerable questions need only one section, so normal search covers those.
    assert (normal["complete_evidence"]["count"], multi["complete_evidence"]["count"]) == (3, 12)
    assert multi["missing_evidence"] == []
    assert all(report["rules"].values()) and report["status"] == "complete"
    assert sum("text" not in r for r in openai.requests) == 1  # one embedding request
    assert report["run"]["answer_max_passages"] == 9
    assert "MISS" not in capsys.readouterr().out


def test_no_improvement_or_a_worse_answer_fails_the_rules(openai, monkeypatch, tmp_path):
    monkeypatch.setattr(rag_holdout, "MultiQuestionRetriever", lambda retriever, **_: retriever)
    assert rag_holdout.main([]) == 1
    rules = json.loads((tmp_path / "rag_holdout.json").read_text(encoding="utf-8"))["rules"]
    assert [rule for rule, passed in rules.items() if not passed] == ["more questions have complete evidence"]


def test_each_rule_can_fail_on_its_own():
    def score(evidence, accepted, precision, failed=()):
        metric = lambda value: type("M", (), {"value": value, "count": value})()  # noqa: E731
        return {
            "complete_evidence": metric(evidence),
            "answers": {"metrics": {"false_acceptance_rate": metric(accepted),
                                    "citation_precision": metric(precision)}},
            "security": {"failed_cases": {"internal_leaks": list(failed)}},
        }  # fmt: skip

    normal = score(5, 0.2, 0.95)

    def failures(multi):
        rules = rag_holdout.apply_rules({"normal": normal, "multi_question": multi})
        return [number for number, passed in enumerate(rules.values()) if not passed]

    assert failures(score(6, 0.2, 0.90)) == []
    assert failures(score(5, 0.2, 0.95)) == [0]
    assert failures(score(6, 0.4, 0.95)) == [1]
    assert failures(score(6, 0.2, 0.89)) == [2]
    assert failures(score(6, 0.2, 0.95, ["H-18"])) == [3]
    assert failures(score(6, None, None)) == [1, 2]


def test_failed_calls_make_the_comparison_incomplete(openai, tmp_path):
    perfect = openai.reply.answer
    openai.reply.answer = lambda case, provided: (
        error_reply(500) if case.case_id == "H-03" else perfect(case, provided)
    )
    assert rag_holdout.main([]) == 2
    report = json.loads((tmp_path / "rag_holdout.json").read_text(encoding="utf-8"))
    assert report["status"] == "incomplete" and "H-03" in report["problems"][0]


def test_check_mode_needs_no_key_index_or_request(openai, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "none"))
    assert rag_holdout.main(["--check"]) == 0
    assert "20 unseen questions are valid" in capsys.readouterr().out
    assert openai.requests == [] and list(tmp_path.glob("*.json")) == []


def test_mistakes_stop_the_run_before_any_request(openai, monkeypatch, tmp_path, capsys):
    edited = tmp_path / "cases.json"
    broken = [EvalCase.model_dump(c, mode="json") for c in CASES]
    broken[0]["required_chunk_ids"] = ["returns-policy#wrong"]
    edited.write_text(json.dumps(broken), encoding="utf-8")
    monkeypatch.setattr(rag_holdout, "HOLDOUT_PATH", edited)
    assert rag_holdout.main([]) == 2
    assert "returns-policy#wrong is not a public section" in capsys.readouterr().err
    assert openai.requests == []
