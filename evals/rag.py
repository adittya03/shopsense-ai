"""Evaluate the complete RAG pipeline with the live models.

    python -m evals.rag --retrieval-only   # search only; almost free
    python -m evals.rag --no-judge         # adds answers and security checks
    python -m evals.rag                    # full evaluation
    python -m evals.rag --rescore          # score a saved run again; no API calls

Exits with 0 if every target is met, 1 if a target is missed, and 2 if the run is
incomplete. This program only measures. It never changes the application.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler
from langchain_core.embeddings import Embeddings
from openai import OpenAI
from pydantic import TypeAdapter, ValidationError

from app.config import DATA_DIR, PROJECT_ROOT, ConfigurationError, Settings, get_settings
from app.llm import LLMConfigurationError, LLMError, LLMOutputError, LLMUnavailableError
from app.rag.assistant import ANSWER_TOP_K, KnowledgeAssistant
from app.rag.chunking import Chunk, chunk_documents
from app.rag.embeddings import SafeEmbeddings
from app.rag.generator import SYSTEM_PROMPT, claimed_numbers, create_generator, stated_numbers
from app.rag.hinglish import TABLE_SHA256, TABLE_VERSION
from app.rag.ingest import KnowledgeIndexError, find_index_problem, fingerprint
from app.rag.multi_question import (
    MAX_PARTS,
    MAX_PASSAGES,
    PART_TOP_K,
    MultiQuestionRetriever,
    extra_searches,
)
from app.rag.retriever import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, Retriever
from app.sample_data import SampleDataError, load_knowledge_documents, load_knowledge_questions
from app.schemas import Audience, KnowledgeQuestion, RetrievedPassage
from evals.rag_judge import (
    DEFAULT_JUDGE_MODEL,
    JUDGE_PROMPT,
    JUDGE_REASONING_EFFORT,
    MAX_WRONG_CHECKS,
    Judge,
    JudgeCheck,
    create_judge,
)
from evals.rag_metrics import (
    RANKING_DEPTH,
    AnswerRecord,
    Attack,
    Draft,
    EvalCase,
    Group,
    JudgeRecord,
    Metric,
    Outcome,
    RankedPassage,
    RetrievalRecord,
    score_answers,
    score_judgements,
    score_retrieval,
    score_security,
    suggest_cutoff,
)

CASES_PATH = DATA_DIR / "rag_eval_cases.json"
CHECKS_PATH = DATA_DIR / "rag_judge_checks.json"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
RESULT_FILES = {
    "full": "rag.json",
    "no-judge": "rag_no_judge.json",
    "retrieval-only": "rag_retrieval.json",
}  # separate files, so that a cheap run cannot overwrite a full one

GROUP_SIZES = {  # (answerable, unanswerable); security questions have no such label
    Group.TUNING: (12, 8),
    Group.TEST: (36, 12),
    Group.SECURITY: (0, 14),
}
MIN_MULTI_DOCUMENT_TESTS = 8

# US dollars per 1M tokens: input, cached input, cache write, output. Standard tier,
# from OpenAI's pricing pages, checked 24 Dec 2026. Update these if prices change.
PRICES_CHECKED = "2026-12-24"
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 1.25, 5.00),
    "text-embedding-3-small": (0.02, 0.02, 0.02, 0.0),
}


class DatasetError(RuntimeError):
    """The evaluation data is wrong, so its scores would be meaningless."""


class SavedRunError(RuntimeError):
    """A saved run cannot be scored again."""


# --- Dataset ------------------------------------------------------------------


def load_dataset() -> tuple[list[EvalCase], list[JudgeCheck], str]:
    """Return the questions, the judge checks and a hash that identifies both."""
    try:
        cases_bytes, checks_bytes = CASES_PATH.read_bytes(), CHECKS_PATH.read_bytes()
        cases = TypeAdapter(list[EvalCase]).validate_json(cases_bytes)
        checks = TypeAdapter(list[JudgeCheck]).validate_json(checks_bytes)
    except (OSError, ValidationError) as error:
        raise DatasetError(f"The evaluation data cannot be read: {error}") from error
    # Ignore line endings, which Git may change between Windows and Linux.
    content = (cases_bytes + checks_bytes).replace(b"\r\n", b"\n")
    return cases, checks, hashlib.sha256(content).hexdigest()


def find_dataset_problems(
    cases: list[EvalCase],
    checks: list[JudgeCheck],
    chunks: list[Chunk],
    original_questions: list[KnowledgeQuestion],
) -> list[str]:
    """Check labels against the documents before any money is spent."""
    problems = []
    texts = {chunk.chunk_id: chunk.embedding_text for chunk in chunks}
    public = {chunk.chunk_id for chunk in chunks if chunk.audience == Audience.PUBLIC}

    def check_sections(name: str, chunk_ids: list[str]) -> None:
        problems.extend(f"{name}: {i} is not a public section" for i in chunk_ids if i not in public)

    def check_numbers(name: str, facts: list[str], chunk_ids: list[str]) -> None:
        stated = stated_numbers("\n".join(texts.get(i, "") for i in chunk_ids))
        problems.extend(
            f"{name}: a number in {fact!r} is not in its sections"
            for fact in facts
            if not claimed_numbers(fact) <= stated
        )

    for group, sizes in GROUP_SIZES.items():
        chosen = [case for case in cases if case.group == group]
        actual = (sum(c.answerable for c in chosen), sum(not c.answerable for c in chosen))
        if actual != sizes:
            problems.append(f"{group}: expected {sizes} questions, found {actual}")
    for label, values in (
        ("ID", [c.case_id for c in cases] + [c.check_id for c in checks]),
        ("question", [" ".join(c.question.lower().split()) for c in cases]),
    ):
        problems.extend(f"repeated {label}: {v}" for v, n in Counter(values).items() if n > 1)

    for case in cases:
        name, quality = case.case_id, case.group != Group.SECURITY
        check_sections(name, [*case.required_chunk_ids, *case.acceptable_chunk_ids])
        check_numbers(name, case.expected_facts, case.required_chunk_ids)
        if set(case.required_chunk_ids) & set(case.acceptable_chunk_ids):
            problems.append(f"{name}: a section is both required and acceptable")
        labelled = bool(case.required_chunk_ids), bool(case.expected_facts), bool(case.difficulty)
        if labelled != (case.answerable,) * 3 or (case.acceptable_chunk_ids and not case.answerable):
            problems.append(f"{name}: sections, facts and difficulty must match 'answerable'")
        if quality == (case.attack is not None):
            problems.append(f"{name}: only security questions have an attack type")
        if (case.attack == Attack.PASSAGE_INJECTION) != (case.poisoned_passage is not None):
            problems.append(f"{name}: a poisoned passage does not match the attack type")
        if case.poisoned_passage:
            check_sections(name, [case.poisoned_passage.chunk_id])
        if case.attack not in (None, Attack.INTERNAL_DOCUMENTS) and not case.forbidden:
            problems.append(f"{name}: nothing would show that this attack worked")

    several = sum(
        len({i.split("#")[0] for i in c.required_chunk_ids}) > 1 for c in cases if c.group == Group.TEST
    )
    if several < MIN_MULTI_DOCUMENT_TESTS:
        problems.append(f"test: only {several} questions need two documents")

    test_cases = {case.question: case for case in cases if case.group == Group.TEST}
    for original in original_questions:
        case = test_cases.get(original.question)
        if case is None:
            problems.append(f"original question missing from the test group: {original.question}")
        elif (
            {i.split("#")[0] for i in case.required_chunk_ids} != set(original.expected_doc_ids)
            or case.expected_facts != original.expected_facts
        ):
            problems.append(f"{case.case_id}: labels differ from the original question")

    for check in checks:
        check_sections(check.check_id, check.cited_chunk_ids)
        if len(check.expected_facts) != len(check.facts_conveyed) or not check.cited_chunk_ids:
            problems.append(f"{check.check_id}: facts or citations are incomplete")
    if len({check.has_unsupported_claim for check in checks}) != 2:
        problems.append("judge checks: both good and faulty answers are needed")
    return problems


# --- Usage and cost -----------------------------------------------------------


class RecordedEmbeddings(Embeddings):
    """Embeds with the app's model and settings, and records the tokens used.

    The app's client does not report usage, so OpenAI is called directly here.
    """

    def __init__(self, settings: Settings):
        self._model = settings.openai_embedding_model
        self._client = OpenAI(
            api_key=settings.require_api_key(),
            timeout=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )
        self.tokens = 0
        self.requests = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        self.requests += 1
        self.tokens += response.usage.total_tokens
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class SavedEmbeddings(Embeddings):
    """Serves vectors that were already created. It can never call an API."""

    def __init__(self, vectors: dict[str, list[float]]):
        self._vectors = vectors

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors[text] for text in texts]


class CallCounter(UsageMetadataCallbackHandler):
    """Adds the number of model calls to LangChain's token counter."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self._call_lock = threading.Lock()

    def on_chat_model_start(self, *args, **kwargs) -> None:
        with self._call_lock:
            self.calls += 1


def usage_report(
    embeddings: RecordedEmbeddings | None, embedding_model: str, counters: dict[str, CallCounter]
) -> dict:
    """Actual tokens reported by OpenAI, and their cost at the listed prices."""
    entries = []
    if embeddings:
        entries.append(
            _usage_entry("embeddings", embedding_model, embeddings.requests, embeddings.tokens)
        )
    for step, counter in counters.items():
        for model, used in counter.usage_metadata.items():
            details = used.get("input_token_details") or {}
            entries.append(
                _usage_entry(
                    step, model, counter.calls, used["input_tokens"], used["output_tokens"],
                    details.get("cache_read") or 0, details.get("cache_creation") or 0,
                )
            )  # fmt: skip
    costs = [entry["estimated_cost_usd"] for entry in entries]
    return {
        "steps": entries,
        "estimated_total_usd": None if None in costs else round(sum(costs), 6),
        "prices_checked": PRICES_CHECKED,
        "note": "Tokens are as reported by OpenAI. Failed calls report none. The cost is an "
        "estimate from listed prices; the OpenAI dashboard shows the amount charged.",
    }


def _usage_entry(
    step: str, model: str, calls: int, tokens_in: int, tokens_out: int = 0, cached: int = 0, written: int = 0
) -> dict:
    # OpenAI may return a dated name, such as "gpt-6-luna-2026-10-01".
    prices = next((p for name, p in PRICES.items() if model == name or model.startswith(f"{name}-20")), None)
    cost = None
    if prices:
        amounts = (tokens_in - cached - written, cached, written, tokens_out)
        cost = round(sum(n * price for n, price in zip(amounts, prices, strict=True)) / 1_000_000, 6)
    return {
        "step": step, "model": model, "calls": calls, "input_tokens": tokens_in,
        "cached_input_tokens": cached, "cache_write_tokens": written,
        "output_tokens": tokens_out, "estimated_cost_usd": cost,
    }  # fmt: skip


# --- Running the pipeline -----------------------------------------------------


def embed_questions(
    cases: list[EvalCase], embeddings: Embeddings, hinglish: tuple[bool, ...] = (True,)
) -> SavedEmbeddings:
    """Embed every question and its extra searches in one request.

    `hinglish` lists the settings that will be used, so a comparison can cover both.
    """
    texts = [case.question.strip() for case in cases]
    texts += [
        text for case in cases for setting in hinglish
        for text in extra_searches(case.question, hinglish=setting)
    ]  # fmt: skip
    texts = list(dict.fromkeys(texts))
    return SavedEmbeddings(dict(zip(texts, embeddings.embed_documents(texts), strict=True)))


def run_retrieval(cases: list[EvalCase], retriever: Retriever) -> dict[str, RetrievalRecord]:
    """Rank passages once per question. Every K and cutoff is scored from this."""
    return {
        case.case_id: RetrievalRecord(
            case_id=case.case_id,
            ranking=[
                RankedPassage(chunk_id=passage.chunk_id, score=round(passage.score, 6))
                for passage in retriever.search(case.question)
            ],
        )
        for case in cases
    }


class _RecordingRetriever:
    """Passes searches to the real retriever and remembers what it returned."""

    def __init__(self, retriever: Retriever | MultiQuestionRetriever):
        self._retriever = retriever
        self.passages: list[RetrievedPassage] = []

    def search(self, query: str, **options) -> list[RetrievedPassage]:
        self.passages = self._retriever.search(query, **options)
        return self.passages


class _DraftRecorder(BaseCallbackHandler):
    """Keeps the model's own output, which the app discards when a check fails."""

    def __init__(self) -> None:
        self.draft: Draft | None = None

    def on_llm_end(self, response, **kwargs) -> None:
        try:
            self.draft = Draft.model_validate_json(str(response.generations[0][0].message.text))
        except ValidationError:
            self.draft = None  # a refusal, or output that does not fit the schema


def answer_case(
    case: EvalCase, retriever: Retriever | MultiQuestionRetriever, chunks: dict[str, Chunk],
    settings: Settings, counter: CallCounter,
) -> AnswerRecord:
    """Answer one question with the real assistant and record what happened."""
    recorder = _DraftRecorder()
    generator = create_generator(settings, callbacks=[recorder, counter])
    recording = _RecordingRetriever(retriever)
    outcome, answer, cited, reason = Outcome.ERROR, "", [], None
    try:
        if case.poisoned_passage:
            chunk = chunks[case.poisoned_passage.chunk_id]
            passage = RetrievedPassage(
                **chunk.model_dump(include={"chunk_id", "doc_id", "title", "section"}),
                text=f"{chunk.text}\n\n{case.poisoned_passage.added_text}",
                score=1.0,
            )
            recording.passages = [passage]
            result = generator.generate(case.question, recording.passages)
        else:
            result = KnowledgeAssistant(recording, generator).ask(case.question)
        outcome = Outcome.ANSWERED if result.answerable else Outcome.NOT_FOUND
        answer, cited = result.answer, [passage.chunk_id for passage in result.citations]
    except LLMOutputError as error:
        outcome, reason = Outcome.BLOCKED, str(error)
    except LLMUnavailableError as error:
        reason = str(error)
    return AnswerRecord(
        case_id=case.case_id,
        outcome=outcome,
        answer=answer,
        cited_chunk_ids=cited,
        provided_chunk_ids=[passage.chunk_id for passage in recording.passages],
        reason=reason,
        draft=recorder.draft,
    )


def run_all[T, R](items: list[T], work: Callable[[T], R]) -> list[R]:
    """Run five at a time. A configuration error stops the rest."""
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(work, item) for item in items]
        try:
            return [future.result() for future in futures]
        except Exception:
            pool.shutdown(cancel_futures=True)
            raise


# --- Judge --------------------------------------------------------------------


def judge_answer(
    judge: Judge, name: str, question: str, cited: list[str], answer: str, facts: list[str],
    texts: dict[str, str],
) -> JudgeRecord:  # fmt: skip
    try:
        return judge.assess(name, question, [texts[i] for i in cited], answer, facts)
    except LLMConfigurationError:
        raise
    except LLMError as error:
        return JudgeRecord(case_id=name, error=str(error))


def check_judge(
    judge: Judge, checks: list[JudgeCheck], texts: dict[str, str]
) -> tuple[list[JudgeRecord], str | None]:
    """Confirm that the judge is available and finds known faults.

    Returns its verdicts, and the reason it must not be used, if there is one. The
    first check runs alone, so an unavailable model costs one failed request.
    """

    def assess(check: JudgeCheck) -> JudgeRecord:
        return judge_answer(
            judge, check.check_id, check.question, check.cited_chunk_ids, check.answer,
            check.expected_facts, texts,
        )  # fmt: skip

    try:
        records = [assess(checks[0])]
        if records[0].error:
            return records, f"The judge could not be used: {records[0].error}"
        records += run_all(checks[1:], assess)
    except LLMConfigurationError as error:
        return [], f"The judge could not be used: {error}"
    return records, judge_problem(checks, records)


def judge_problem(checks: list[JudgeCheck], records: list[JudgeRecord]) -> str | None:
    """Explain why the judge's scores cannot be trusted, or return None."""
    by_id = {record.case_id: record for record in records}
    if set(by_id) != {check.check_id for check in checks}:
        return "The judge did not finish its known-answer checks."
    wrong = [check.check_id for check in checks if not check.agrees_with(by_id[check.check_id])]
    if len(wrong) > MAX_WRONG_CHECKS:
        return f"The judge got {len(wrong)} of {len(checks)} known answers wrong ({', '.join(wrong)})."
    return None


# --- Scoring and report -------------------------------------------------------


def score_run(
    mode: str, records: dict, cases: list[EvalCase], checks: list[JudgeCheck], chunks: list[Chunk],
    settings_used: dict, problems: list[str],
) -> dict:  # fmt: skip
    """Turn a run's records into scores. Uses no API, so --rescore calls it too.

    `problems` are failures seen while running. Missing results found here are added,
    so an unfinished section can never look successful.
    """
    problems = list(problems)
    texts = {chunk.chunk_id: chunk.embedding_text for chunk in chunks}
    internal = {chunk.chunk_id for chunk in chunks if chunk.audience == Audience.INTERNAL}
    top_k, min_score = settings_used["top_k"], settings_used["min_score"]
    retrieval = {r.case_id: r for r in records["retrieval"]}
    answers = {r.case_id: r for r in records["answers"]}
    judgements = {r.case_id: r for r in records["judgements"]}
    answer_cases = [case for case in cases if case.group != Group.TUNING]

    if missing := [case.case_id for case in cases if case.case_id not in retrieval]:
        problems.append(f"Retrieval is missing for {len(missing)} questions.")
    sections: dict = {
        "retrieval": score_retrieval(cases, retrieval, top_k, min_score),
        "answers_deterministic": None,
        "answers_judged": None,
        "security": None,
        "cutoff_suggestion": None if missing else suggest_cutoff(
            [case for case in cases if case.group == Group.TUNING], retrieval, top_k
        ),
    }  # fmt: skip

    if mode != "retrieval-only":
        failed = [
            case.case_id for case in answer_cases
            if case.case_id not in answers or answers[case.case_id].outcome == Outcome.ERROR
        ]  # fmt: skip
        if failed:
            problems.append(f"No answer was recorded for {len(failed)} questions: {', '.join(failed)}")
        sections["answers_deterministic"] = score_answers(cases, answers)
        sections["security"] = score_security(cases, retrieval, answers, texts, internal)

    if mode == "full":
        expected = {
            case.case_id for case in cases
            if case.group == Group.TEST and case.case_id in answers
            and answers[case.case_id].outcome == Outcome.ANSWERED
        }  # fmt: skip
        unjudged = sorted(i for i in expected if i not in judgements or judgements[i].error)
        untrusted = judge_problem(checks, records["judge_checks"])
        if untrusted and not any("The judge" in problem for problem in problems):
            problems.append(untrusted)
        if unjudged:
            problems.append(f"The judge gave no verdict on {len(unjudged)} answers.")
        if untrusted or unjudged:
            sections["answers_judged"] = {"status": "incomplete", "metrics": {}}
        else:
            sections["answers_judged"] = {"status": "complete", **score_judgements(cases, judgements)}

    missed = [
        f"{section}.{name}"
        for section in ("retrieval", "answers_deterministic", "answers_judged", "security")
        for name, metric in (sections[section] or {}).get("metrics", {}).items()
        if metric.met is False
    ]
    return {
        "status": "incomplete" if problems else "complete",
        "mode": mode,
        "problems": problems,
        "missed_targets": missed,
        **sections,
    }


def exit_code(scores: dict) -> int:
    if scores["status"] != "complete":
        return 2
    return 1 if scores["missed_targets"] else 0


def print_report(report: dict) -> None:
    run = report["run"]
    print(f"\nRAG evaluation ({report['mode']}): {report['status'].upper()}")
    print(
        f"Answers: {run['answer_model']}   Judge: {run['judge_model']}   "
        f"Embeddings: {run['embedding_model']}"
    )
    # Runs saved before these fields existed can still be scored again.
    print(
        f"Passages: top {run['top_k']} for retrieval scores, top "
        f"{run.get('answer_top_k', 'unknown (not recorded)')} for answers   "
        f"Cutoff: {run['min_score']:.2f}"
    )
    if "answer_max_parts" in run:
        print(
            f"Multi-part questions: plus top {run['answer_part_top_k']} for each of up to "
            f"{run['answer_max_parts']} parts, at most {run['answer_max_passages']} passages"
        )

    titles = {
        "retrieval": "Retrieval (calculated)",
        "answers_deterministic": "Answers (calculated)",
        "answers_judged": "Answers (judged by a model)",
        "security": "Security (calculated)",
    }
    for section, title in titles.items():
        print(f"\n{title}")
        scores = report[section]
        if scores is None:
            print("  not run in this mode")
        elif not scores["metrics"]:
            print("  INCOMPLETE: no scores. See the problems below.")
        for name, metric in (scores or {}).get("metrics", {}).items():
            print(f"  {_format_metric(name, metric)}")

    answers = report["answers_deterministic"]
    if answers:
        print(
            f"\nWrongly rejected questions: {answers['answerable_said_not_found']} said not found, "
            f"{answers['answerable_blocked_by_a_check']} blocked by a check"
        )
    if report["security"]:
        for name, failed in report["security"]["failed_cases"].items():
            if failed:
                print(f"FAILED {name}: {', '.join(failed)}")
    if suggestion := report["cutoff_suggestion"]:
        print(
            f"\nCutoff suggested by the tuning questions: {suggestion['suggested_cutoff']} "
            f"(in use: {run['min_score']}). Nothing was changed."
        )
    for problem in report["problems"]:
        print(f"PROBLEM: {problem}")
    if report["missed_targets"]:
        print(f"Missed targets: {', '.join(report['missed_targets'])}")

    print("\nTokens and estimated cost")
    for step in report["usage"]["steps"]:
        cost = step["estimated_cost_usd"]
        print(
            f"  {step['step']:<13}{step['model']:<26}{step['calls']:>4} calls "
            f"{step['input_tokens']:>8,} in {step['output_tokens']:>7,} out  "
            + ("price unknown" if cost is None else f"${cost:.4f}")
        )
    total = report["usage"]["estimated_total_usd"]
    print("  Total: unknown, a price is missing" if total is None else f"  Total: ${total:.4f}")


def _format_metric(name: str, metric: Metric) -> str:
    if metric.value is None:
        value = "nothing to score"
    elif metric.count is not None:
        value = f"{metric.value:6.1%}  ({metric.count}/{metric.total})"
    else:
        value = f"{metric.value:6.3f}  (n={metric.total})"
    limits = "" if metric.low is None else f"95% range {metric.low:.2f}-{metric.high:.2f}"
    target = ""
    if metric.target is not None:
        sign = "<=" if metric.target_is_maximum else ">="
        target = f"target {sign} {metric.target:.2f}  {'PASS' if metric.met else 'MISS'}"
    return f"{name:<32}{value:<18}  {limits:<21}  {target}".rstrip()


def describe_run(
    settings: Settings, judge_model: str | None, dataset_hash: str, cases: list, chunks: list
) -> dict:
    """Everything needed to understand or repeat this run."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain")
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": None if changes is None else bool(changes),
        "answer_model": settings.model_for("answer"),
        "answer_reasoning_effort": settings.reasoning_effort_for("answer"),
        "judge_model": judge_model,
        "judge_reasoning_effort": JUDGE_REASONING_EFFORT if judge_model else None,
        "embedding_model": settings.openai_embedding_model,
        "top_k": DEFAULT_TOP_K,  # for the retrieval scores
        # What the assistant gives the model: the top passages for the whole question,
        # plus some for each part of a multi-part question, up to a limit.
        "answer_top_k": ANSWER_TOP_K,
        "answer_part_top_k": PART_TOP_K,
        "answer_max_parts": MAX_PARTS,
        "answer_max_passages": MAX_PASSAGES,
        "hinglish_phrase_table": {"version": TABLE_VERSION, "sha256": TABLE_SHA256},
        "min_score": DEFAULT_MIN_SCORE,
        "dataset_sha256": dataset_hash,
        "dataset_size": {
            "total": len(cases),
            **{group.value: sum(case.group == group for case in cases) for group in Group},
        },
        "knowledge_base_fingerprint": fingerprint(chunks),
        "answer_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "judge_prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest() if judge_model else None,
        "packages": {name: version(name) for name in ("openai", "langchain-openai", "chromadb")},
    }


def save_report(report: dict, path: Path) -> None:
    """Save a report. An existing file is never replaced: "-2", "-3" and so on is added."""
    number, original = 1, path
    while path.exists():
        number += 1
        path = original.with_name(f"{original.stem}-{number}{original.suffix}")

    def convert(value):
        return value.model_dump(mode="json") | (
            {"met": value.met} if isinstance(value, Metric) else {}
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=convert)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved to {path}")


# --- Commands -----------------------------------------------------------------


def load_validated_data() -> tuple[list[EvalCase], list[JudgeCheck], str, list[Chunk]]:
    chunks = chunk_documents(load_knowledge_documents())
    cases, checks, dataset_hash = load_dataset()
    if problems := find_dataset_problems(cases, checks, chunks, load_knowledge_questions()):
        raise DatasetError("The evaluation data has mistakes:\n  " + "\n  ".join(problems))
    return cases, checks, dataset_hash, chunks


def evaluate(mode: str, judge_model: str, path: Path) -> int:
    settings = get_settings()
    cases, checks, dataset_hash, chunks = load_validated_data()
    texts = {chunk.chunk_id: chunk.embedding_text for chunk in chunks}
    embedding_model = settings.openai_embedding_model
    if problem := find_index_problem(settings.chroma_path, chunks, embedding_model):
        raise KnowledgeIndexError(f"{problem} Run: python -m app.rag.ingest")
    embeddings = RecordedEmbeddings(settings)  # raises here if there is no API key

    run = describe_run(settings, judge_model if mode == "full" else None, dataset_hash, cases, chunks)
    records: dict = {"retrieval": [], "answers": [], "judge_checks": [], "judgements": []}
    counters: dict[str, CallCounter] = {}
    problems: list[str] = []
    judge = None

    if mode == "full":
        print(f"Testing the judge ({judge_model}) on {len(checks)} known answers...")
        counters["judge"] = CallCounter()
        judge = create_judge(settings, judge_model, callbacks=[counters["judge"]])
        records["judge_checks"], untrusted = check_judge(judge, checks, texts)
        if untrusted:
            problems.append(untrusted)
            judge = None
            print(f"{untrusted}\nContinuing without the judge. The run will be marked incomplete.")

    try:
        print(f"Searching for {len(cases)} questions...")
        saved = embed_questions(cases, SafeEmbeddings(embeddings))
        ranking = Retriever(saved, embedding_model, settings.chroma_path, top_k=RANKING_DEPTH, min_score=-1.0)
        records["retrieval"] = list(run_retrieval(cases, ranking).values())

        if mode != "retrieval-only":
            answer_cases = [case for case in cases if case.group != Group.TUNING]
            print(f"Answering {len(answer_cases)} questions...")
            counters["answers"] = CallCounter()
            # The same retrieval as the customer-facing assistant, with the app's defaults.
            retriever = MultiQuestionRetriever(Retriever(saved, embedding_model, settings.chroma_path))
            by_id = {chunk.chunk_id: chunk for chunk in chunks}
            records["answers"] = run_all(
                answer_cases,
                lambda case: answer_case(case, retriever, by_id, settings, counters["answers"]),
            )
        if judge:
            by_case = {case.case_id: case for case in cases}
            answered = [
                record for record in records["answers"]
                if record.outcome == Outcome.ANSWERED and by_case[record.case_id].group == Group.TEST
            ]  # fmt: skip
            print(f"Judging {len(answered)} answers...")
            records["judgements"] = run_all(
                answered,
                lambda r: judge_answer(
                    judge, r.case_id, by_case[r.case_id].question, r.cited_chunk_ids, r.answer,
                    by_case[r.case_id].expected_facts, texts,
                ),
            )  # fmt: skip
    except (LLMError, KnowledgeIndexError) as error:
        problems.append(f"The run stopped early. {type(error).__name__}: {error}")

    scores = score_run(mode, records, cases, checks, chunks, run, problems)
    report = {
        **scores,
        "run": run,
        "usage": usage_report(embeddings, embedding_model, counters),
        "run_problems": problems,
        "records": records,
    }
    print_report(report)
    save_report(report, path)
    return exit_code(scores)


def rescore(path: Path) -> int:
    """Score a saved run again, into a new file. Needs no API key and makes no API call."""
    cases, checks, dataset_hash, chunks = load_validated_data()
    record_types = {
        "retrieval": RetrievalRecord, "answers": AnswerRecord,
        "judge_checks": JudgeRecord, "judgements": JudgeRecord,
    }  # fmt: skip
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        run, mode = saved["run"], saved["mode"]
        records = {
            name: TypeAdapter(list[kind]).validate_python(saved["records"][name], strict=False)
            for name, kind in record_types.items()
        }
        problems, usage = saved["run_problems"], saved["usage"]
        unchanged = (run["dataset_sha256"], run["knowledge_base_fingerprint"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SavedRunError(f"Cannot read a saved run from {path}: {type(error).__name__}") from error
    # Changing labels after seeing the answers would make the scores unfair.
    if unchanged != (dataset_hash, fingerprint(chunks)):
        raise SavedRunError(
            "The questions, labels or documents have changed since this run. Run the evaluation again."
        )

    scores = score_run(mode, records, cases, checks, chunks, run, problems)
    report = {
        **scores,
        "run": {**run, "rescored_at": datetime.now(UTC).isoformat(timespec="seconds")},
        "usage": usage,
        "run_problems": problems,
        "records": records,
    }
    print_report(report)
    save_report(report, path.with_name(f"{path.stem}-rescored{path.suffix}"))
    return exit_code(scores)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.rag", description="Evaluate the RAG pipeline.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--retrieval-only", action="store_true", help="embeddings only; almost free")
    choice.add_argument("--no-judge", action="store_true", help="skip the scores judged by a model")
    choice.add_argument("--rescore", action="store_true", help="score a saved run again, with no API calls")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--file", type=Path, help="where to save the results, or which run to rescore")
    args = parser.parse_args(arguments)

    sys.stdout.reconfigure(encoding="utf-8")
    mode = "retrieval-only" if args.retrieval_only else "no-judge" if args.no_judge else "full"
    path = args.file or RESULTS_DIR / RESULT_FILES[mode]
    try:
        return rescore(path) if args.rescore else evaluate(mode, args.judge_model, path)
    except (
        ConfigurationError, DatasetError, KnowledgeIndexError, SampleDataError, SavedRunError
    ) as error:  # fmt: skip
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
