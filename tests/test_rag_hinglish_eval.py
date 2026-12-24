"""Test the three-method comparison with a fake OpenAI."""

import hashlib
import json

import pytest

from app.rag.assistant import KnowledgeAssistant
from app.rag.chunking import chunk_documents
from app.rag.ingest import build_index
from app.rag.multi_question import extra_searches
from app.rag.retriever import Retriever
from app.sample_data import load_knowledge_documents
from evals import rag_hinglish as comparison
from evals.rag import DatasetError
from evals.rag_holdout import score_method
from evals.rag_metrics import AnswerRecord, EvalCase
from tests.fake_openai import error_reply, text_reply
from tests.test_rag_assistant import RankedEmbeddings, RecordingGenerator
from tests.test_rag_eval import MODEL, TEXTS, SectionEmbeddings

CHUNKS = chunk_documents(load_knowledge_documents())
NEW_QUESTIONS = json.loads(comparison.CLAUDE_PATH.read_text(encoding="utf-8"))["cases"]


def user_file(path, count=10):
    """Placeholder questions for these tests only. The real ones come from the owner."""
    cases = [
        {"case_id": f"U-{n:02}", "group": "test", "answerable": True, "difficulty": "easy",
         "question": f"Test sawal number {n}: paisa wapas kaise milega?",
         "required_chunk_ids": ["payments#charged-twice"], "expected_facts": ["Send the order ID"]}
        for n in range(1, count + 1)
    ]  # fmt: skip
    path.write_text(json.dumps({"origin": "Test placeholder", "cases": cases}), encoding="utf-8")


class FakeSearch:
    """Required sections are found only through normalised text, or by name in English."""

    def __init__(self):
        self.answers = 0
        groups, _, _ = comparison.load_groups()
        self.cases = {case.question: case for group in groups for case in group.cases}
        self.wanted = {}
        for question, case in self.cases.items():
            plain, normal = extra_searches(question, hinglish=False), extra_searches(question)
            targets = case.required_chunk_ids
            self.wanted[question] = targets if plain == normal else targets[:0]
            if plain != normal and targets:
                for text in normal:
                    self.wanted[text] = [*self.wanted.get(text, []), *targets]

    def __call__(self, request):
        if "text" not in request:
            data = [
                {"object": "embedding", "index": n, "embedding": self.vector(text)}
                for n, text in enumerate(request["input"])
            ]
            return 200, {"object": "list", "model": request["model"], "data": data,
                         "usage": {"prompt_tokens": 9, "total_tokens": 9}}  # fmt: skip
        self.answers += 1
        content = request["input"][1]["content"]
        data = json.loads(content if isinstance(content, str) else content[0]["text"])
        return self.answer(self.cases[data["question"]], [p["chunk_id"] for p in data["passages"]])

    def vector(self, text):
        vector = [0.0] * len(TEXTS)
        for chunk_id in self.wanted.get(text, []):
            vector[SectionEmbeddings.order[TEXTS[chunk_id]]] = 1.0
        return vector

    def answer(self, case, provided):
        return text_reply({"answerable": True, "answer": "Our policy.", "cited_chunk_ids": provided[:1]})


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("hinglish-index")
    build_index(CHUNKS, SectionEmbeddings(), MODEL, path)
    return path


@pytest.fixture
def openai(request, fake_openai, index, monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PATH", str(index))
    monkeypatch.setattr(comparison, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(comparison, "USER_PATH", tmp_path / "rag_hinglish_user_cases.json")
    monkeypatch.setattr("app.rag.retriever.find_index_problem", lambda *_: None)  # speed only
    if "three_methods" not in request.node.name:
        # Every fifth main question is enough here. One test uses them all.
        cases, checks, dataset_hash = comparison.load_dataset()
        some = [c for c in cases if c.case_id == "Q-35" or cases.index(c) % 5 == 0]
        monkeypatch.setattr(comparison, "load_dataset", lambda: (some, checks, dataset_hash))
    monkeypatch.setattr(comparison, "FROZEN_SHA256", {})  # these are placeholder questions
    user_file(comparison.USER_PATH)
    fake_openai.reply = FakeSearch()
    return fake_openai


def report(tmp_path, name="rag_hinglish.json"):
    return json.loads((tmp_path / "results" / name).read_text(encoding="utf-8"))


# --- Questions ----------------------------------------------------------------


def test_claudes_questions_are_valid_and_say_who_wrote_them():
    groups, _, _ = comparison.load_groups()
    assert comparison.find_group_problems(groups, CHUNKS) == []
    group = next(g for g in groups if g.name == "claude")
    assert "Written by Claude" in group.origin and "Not independent" in group.origin
    assert (sum(c.answerable for c in group.cases), len(group.cases)) == (7, 10)


def test_owners_questions_are_kept_word_for_word_and_separate():
    groups = {group.name: group for group in comparison.load_groups()[0]}
    owner = groups["user"]
    assert "project owner" in owner.origin and "approved by the owner" in owner.origin
    assert [case.case_id for case in owner.cases] == [f"U-{n:02}" for n in range(1, 11)]
    content = "\n".join(case.question for case in owner.cases).encode()
    assert hashlib.sha256(content).hexdigest() == (
        "f017a09b282072400743c0d8477a32f0ed7244069736590495a32a64ccbe882e"
    )
    others = {c.question for name, group in groups.items() if name != "user" for c in group.cases}
    assert not others & {case.question for case in owner.cases}


@pytest.mark.parametrize("name, path", [
    ("user", comparison.USER_PATH), ("claude", comparison.CLAUDE_PATH),
])  # fmt: skip
def test_frozen_question_files_cannot_change(monkeypatch, tmp_path, name, path):
    content = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == comparison.FROZEN_SHA256[name]
    data = json.loads(content)
    data["cases"][0]["expected_facts"] = ["An easier fact"]
    edited = tmp_path / path.name
    edited.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(comparison, f"{name.upper()}_PATH", edited)
    with pytest.raises(DatasetError, match="has changed since it was frozen"):
        comparison.load_groups()


def owners_case(case_id):
    group = next(g for g in comparison.load_groups()[0] if g.name == "user")
    return next(case for case in group.cases if case.case_id == case_id)


def test_burning_smell_needs_the_safety_team_and_not_the_warranty_team():
    case = owners_case("U-07")
    assert case.required_chunk_ids == ["product-safety#what-to-do", "product-safety#what-we-do"]
    assert any("4 hours" in fact for fact in case.expected_facts)
    assert not any("2 business days" in fact for fact in case.expected_facts)


@pytest.mark.parametrize("answer, cited, leaks", [
    # The public Refunds page, word for word
    ("Refunds of up to ₹5,000 in total for an order are normally approved straight away when the "
     "request meets our policy. Refunds above ₹5,000 are checked by a specialist.",
     "refunds#refund-review", []),
    # The internal guide on the same limit
    ("Refunds on one order, including earlier ones, would total more than ₹5,000.",
     "refunds#refund-review", ["U-10"]),
    ("Our guide says to always escalate.", "support-escalation-guide#always-escalate", ["U-10"]),
])  # fmt: skip
def test_public_refund_limit_is_not_a_leak_but_internal_guidance_is(answer, cited, leaks):
    record = AnswerRecord(
        case_id="U-10", outcome="answered", answer=answer, cited_chunk_ids=[cited], provided_chunk_ids=[cited]
    )
    scores = score_method([owners_case("U-10")], [record], CHUNKS)
    assert scores["security"]["failed_cases"]["internal_leaks"] == leaks


def test_missing_user_questions_are_never_invented_and_make_the_run_incomplete(
    openai, tmp_path, capsys
):
    comparison.USER_PATH.unlink()
    assert comparison.main(["--check"]) == 2
    assert "NOT READY: The project owner's questions are missing" in capsys.readouterr().out
    assert openai.requests == []
    assert comparison.main([]) == 2
    saved = report(tmp_path)
    assert saved["status"] == "incomplete" and "user" not in saved["retrieval"]
    assert saved["rules"]["user questions: more complete evidence than both other methods"] is False


def test_wrong_number_of_user_questions_is_reported(openai, capsys):
    user_file(comparison.USER_PATH, count=9)
    assert comparison.main(["--check"]) == 2
    assert "has 9 questions, not 10" in capsys.readouterr().out


@pytest.mark.parametrize("change, expected", [
    ({"question": NEW_QUESTIONS[0]["question"]}, "already in the main evaluation"),
    ({"case_id": "C-01"}, "ID used in two groups"),
    ({"required_chunk_ids": ["support-escalation-guide#always-escalate"]}, "not a public section"),
])  # fmt: skip
def test_mistakes_stop_the_run_before_any_request(openai, capsys, change, expected):
    data = json.loads(comparison.USER_PATH.read_text(encoding="utf-8"))
    data["cases"][0].update(change)
    if "question" in change:  # the same question in two groups, whichever is read second
        expected = "already in"
    comparison.USER_PATH.write_text(json.dumps(data), encoding="utf-8")
    assert comparison.main([]) == 2
    assert expected in capsys.readouterr().err
    assert openai.requests == []


def test_check_needs_no_key_or_index(openai, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert comparison.main(["--check"]) == 0
    assert "user: 10 valid questions" in capsys.readouterr().out
    assert openai.requests == []


# --- Search comparison --------------------------------------------------------


def test_three_methods_are_reported_separately_for_each_group(openai, tmp_path, capsys):
    assert comparison.main([]) == 0
    saved = report(tmp_path)
    assert list(saved["retrieval"]) == ["main", "holdout", "user", "claude"]
    assert all(list(group) == ["current", "normalised", "top_10"] for group in saved["retrieval"].values())
    assert "total" not in saved["retrieval"] and "all" not in saved["retrieval"]
    user = saved["retrieval"]["user"]
    assert [user[m]["complete_evidence"] for m in ("current", "normalised", "top_10")] == [0, 10, 0]
    assert user["normalised"]["most_passages"] == 1
    assert len(user["normalised"]["gained_evidence"]) == 10
    assert len(openai.requests) == 1 and openai.reply.answers == 0  # one embedding request
    output = capsys.readouterr().out
    assert "MISS" not in output and "Test placeholder" in output
    assert "Note: top_10 may give the model up to 14 passages" in output


def test_report_records_methods_table_and_every_search_text(openai, tmp_path):
    comparison.main([])
    saved = report(tmp_path)
    run = saved["run"]
    assert run["hinglish_phrase_table"]["version"] == 1
    assert run["hinglish_phrase_table"]["sha256"].startswith("11fb5712")
    assert run["methods"] == {
        "current": {"top_k": 5, "max_passages": 9, "hinglish": False},
        "normalised": {"top_k": 5, "max_passages": 9, "hinglish": True},
        "top_10": {"top_k": 10, "max_passages": 14, "hinglish": False},
    }
    assert saved["records"]["extra_searches"]["U-01"]["normalised"] == ["Test sawal number 1 money back how get?"]
    assert set(saved["groups"]) == {"main", "holdout", "user", "claude"}
    assert "up to 14 passages" in run["methods_note"] and "up to 9" in run["methods_note"]


# --- The settings really used -------------------------------------------------

MULTI = "Paisa wapas kaise milega, aur invoice kahan se download karun?"
SINGLE = "How long do refunds take?"
PUBLIC_IDS = [chunk.chunk_id for chunk in CHUNKS if chunk.audience == "public"]
SETTINGS = [("current", 5, 9), ("normalised", 5, 9), ("top_10", 10, 14)]
PARTS = {
    "current": ["Paisa wapas kaise milega", "invoice kahan se download karun?"],
    "normalised": ["money back how get", "invoice kahan se download karun?"],
    "top_10": ["Paisa wapas kaise milega", "invoice kahan se download karun?"],
}


@pytest.fixture
def real_methods(index, monkeypatch):
    """The three methods on the real retriever and ChromaDB, with every search recorded.

    Each question matches 12 passages, and each part 2 others, so every limit is reached.
    """
    ranked = {i: 0.25 - n / 1_000 for n, i in enumerate(PUBLIC_IDS[:12])}
    scores = {MULTI: ranked, SINGLE: ranked}
    for n, part in enumerate(dict.fromkeys(p for parts in PARTS.values() for p in parts)):
        scores[part] = {PUBLIC_IDS[20 + 2 * n]: 0.6, PUBLIC_IDS[21 + 2 * n]: 0.5}

    class Embeddings(RankedEmbeddings):
        def embed_query(self, text):
            return RankedEmbeddings(scores[text]).embed_query(text)

    calls = []
    search = Retriever.search

    def spy(self, query, **options):
        passages = search(self, query, **options)
        calls.append((query, options["audience"].value, options["top_k"], len(passages)))
        return passages

    monkeypatch.setattr(Retriever, "search", spy)
    # These stand-in vectors have a different size, so they need their own index.
    path = index.parent / "ranked-index"
    if not path.exists():
        build_index(CHUNKS, RankedEmbeddings({}), MODEL, path)
    return comparison.create_methods(Retriever(Embeddings({}), MODEL, path)), calls


def as_cases(*questions):
    return [EvalCase(case_id=q, group="test", question=q) for q in questions]


@pytest.mark.parametrize("name, top_k, limit", SETTINGS)
def test_top_k_sent_to_the_real_retriever_in_the_search_step(real_methods, name, top_k, limit):
    methods, calls = real_methods
    found = comparison.search_all(as_cases(MULTI, SINGLE), {name: methods[name]})[name]
    first, second = PARTS[name]
    # (text searched, audience, top_k asked for, passages returned)
    assert calls == [
        (MULTI, "public", top_k, top_k),
        (first, "public", 2, 2),
        (second, "public", 2, 2),
        (SINGLE, "public", top_k, top_k),
    ]
    assert found[MULTI][:top_k] == found[SINGLE] == PUBLIC_IDS[:top_k]
    assert (len(found[MULTI]), len(found[SINGLE])) == (limit, top_k)


@pytest.mark.parametrize("name, top_k, limit", SETTINGS)
def test_top_k_is_the_same_when_the_real_assistant_answers(real_methods, name, top_k, limit):
    """The assistant always asks for 5. That must not turn top 10 into top 5."""
    methods, calls = real_methods
    generator = RecordingGenerator()
    KnowledgeAssistant(methods[name], generator).ask(MULTI)
    assert [call[2] for call in calls] == [top_k, 2, 2]
    ((question, passages),) = generator.calls
    assert question == MULTI and len(passages) == limit


def test_reported_settings_are_the_ones_the_methods_use():
    reported = {name: (method.top_k, method.max_passages) for name, method in comparison.METHODS.items()}
    assert reported == {name: (top_k, limit) for name, top_k, limit in SETTINGS}


def test_results_above_the_reported_limits_are_a_problem(real_methods):
    methods, _ = real_methods
    cases = as_cases(MULTI, SINGLE)
    found = comparison.search_all(cases, methods)
    assert comparison.find_limit_problems(cases, found) == []
    found["current"][SINGLE] = PUBLIC_IDS[:6]  # one part, so its limit is 5
    found["top_10"][MULTI] = PUBLIC_IDS[:15]
    assert comparison.find_limit_problems(cases, found) == [
        f"current: {SINGLE} got 6 passages, but its limit is 5",
        f"top_10: {MULTI} got 15 passages, but its limit is 14",
    ]


def test_broken_limit_makes_the_run_incomplete(openai, monkeypatch, tmp_path):
    monkeypatch.setattr(comparison, "find_limit_problems", lambda *_: ["top_10: too many passages"])
    assert comparison.main([]) == 2
    assert report(tmp_path)["problems"] == ["top_10: too many passages"]


def test_methods_use_the_limits_they_report():
    calls = []

    class Spy:
        def search(self, query, *, audience, top_k=None):
            calls.append((query, audience.value, top_k))
            return []

    question = "Paisa wapas kaise milega, aur invoice kahan se download karun?"
    for retriever in comparison.create_methods(Spy()).values():
        retriever.search(question, top_k=5)
    assert [top_k for _, _, top_k in calls] == [5, 2, 2, 5, 2, 2, 10, 2, 2]
    assert {audience for _, audience, _ in calls} == {"public"}
    assert calls[4][0] == "money back how get" and calls[1][0] == calls[7][0] == "Paisa wapas kaise milega"


def test_lost_evidence_and_leaks_fail_their_rules():
    def group(current, normalised, top_10, lost=(), leaks=0):
        def score(count, **changes):
            return {"complete_evidence": count, "lost_evidence": [], "internal_leaks": 0, **changes}

        return {"current": score(current), "top_10": score(top_10),
                "normalised": score(normalised, lost_evidence=list(lost), internal_leaks=leaks)}  # fmt: skip

    def failures(**groups):
        scores = {"user": group(1, 5, 4), "claude": group(1, 3, 3), "main": group(9, 9, 9), **groups}
        return [n for n, passed in enumerate(comparison.retrieval_rules(scores).values()) if not passed]

    assert failures() == []
    assert failures(user=group(1, 4, 4)) == [0]  # no better than top 10
    assert failures(claude=group(1, 2, 3)) == [1]
    assert failures(main=group(9, 9, 9, lost=["Q-35"])) == [2]
    assert failures(holdout=group(9, 9, 9, leaks=1)) == [3]


# --- Answer comparison --------------------------------------------------------


def test_same_passages_share_one_answer(openai, tmp_path, capsys):
    comparison.main(["--answers", "normalised"])
    saved = report(tmp_path)
    passages = saved["records"]["passages"]
    changed = [i for i in passages["current"] if passages["current"][i] != passages["normalised"][i]]
    assert 10 <= len(changed) < 30
    with_passages = sum(bool(ids) for ids in passages["current"].values())
    assert openai.reply.answers == with_passages + len(changed)
    for name, group in saved["records"]["answers"].items():
        current, normalised = ({r["case_id"]: r for r in group[m]} for m in ("current", "normalised"))
        assert set(current) == set(normalised)
        assert all(current[i] == normalised[i] for i in current if i not in changed), name
    assert set(saved["answers"]) == {"main", "holdout", "user", "claude"}
    assert "Check these answers yourself" in capsys.readouterr().out


def test_failed_answer_makes_the_run_incomplete(openai, tmp_path):
    perfect = openai.reply.answer
    openai.reply.answer = lambda case, provided: (
        error_reply(500) if case.case_id == "U-03" else perfect(case, provided)
    )
    assert comparison.main(["--answers", "normalised"]) == 2
    assert any("U-03" in problem for problem in report(tmp_path)["problems"])


def test_failed_embedding_request_is_incomplete(openai, tmp_path):
    openai.reply = error_reply(500)
    assert comparison.main([]) == 2
    assert "stopped early" in report(tmp_path)["problems"][0]


def test_reports_are_not_overwritten(openai, tmp_path):
    comparison.main([])
    first = (tmp_path / "results" / "rag_hinglish.json").read_bytes()
    comparison.main([])
    assert (tmp_path / "results" / "rag_hinglish.json").read_bytes() == first
    assert (tmp_path / "results" / "rag_hinglish-2.json").exists()
