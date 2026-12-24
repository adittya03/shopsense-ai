"""Compare normal and multi-question retrieval on questions not used to build them.

    python -m evals.rag_holdout --check   # validate the questions; no API call
    python -m evals.rag_holdout           # about 40 answers, without the judge

Both methods answer the same questions. Exits with 0 if multi-question retrieval
passes every rule below, 1 if it does not, and 2 if the run is incomplete.
"""

import argparse
import hashlib
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.config import DATA_DIR, ConfigurationError, get_settings
from app.llm import LLMError
from app.rag.chunking import Chunk, chunk_documents
from app.rag.embeddings import SafeEmbeddings
from app.rag.generator import claimed_numbers, stated_numbers
from app.rag.ingest import KnowledgeIndexError, find_index_problem
from app.rag.multi_question import MultiQuestionRetriever, split_questions
from app.rag.retriever import Retriever
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience
from evals.rag import (
    RESULTS_DIR,
    CallCounter,
    DatasetError,
    RecordedEmbeddings,
    answer_case,
    describe_run,
    embed_questions,
    load_dataset,
    run_all,
    save_report,
    usage_report,
)
from evals.rag_metrics import (
    MINIMUMS,
    AnswerRecord,
    Attack,
    EvalCase,
    Group,
    Outcome,
    proportion,
    score_answers,
    score_security,
)

HOLDOUT_PATH = DATA_DIR / "rag_holdout_cases.json"
METHODS = ("normal", "multi_question")


def load_holdout() -> tuple[list[EvalCase], str]:
    try:
        content = HOLDOUT_PATH.read_bytes()
        cases = TypeAdapter(list[EvalCase]).validate_json(content)
    except (OSError, ValidationError) as error:
        raise DatasetError(f"The unseen questions cannot be read: {error}") from error
    return cases, hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def find_holdout_problems(
    cases: list[EvalCase], known_cases: list[EvalCase], chunks: list[Chunk]
) -> list[str]:
    """Check the labels, and that no question is already in the main evaluation."""
    problems = []
    public = {c.chunk_id: c.embedding_text for c in chunks if c.audience == Audience.PUBLIC}

    def simplify(question: str) -> str:
        return " ".join(question.lower().split())

    known = {simplify(case.question) for case in known_cases}
    seen: set[str] = set()
    for case in cases:
        name, question = case.case_id, simplify(case.question)
        if question in known:
            problems.append(f"{name}: already in the main evaluation")
        if question in seen or name in seen:
            problems.append(f"{name}: repeated")
        seen |= {question, name}
        problems.extend(f"{name}: {i} is not a public section" for i in case.relevant_chunk_ids - set(public))
        evidence = stated_numbers("\n".join(public.get(i, "") for i in case.required_chunk_ids))
        problems.extend(
            f"{name}: a number in {fact!r} is not in its sections"
            for fact in case.expected_facts
            if not claimed_numbers(fact) <= evidence
        )
        if case.answerable != bool(case.required_chunk_ids) or case.answerable != bool(case.expected_facts):
            problems.append(f"{name}: sections and facts must match 'answerable'")
        if case.group == Group.TUNING or (case.group == Group.SECURITY) != (case.attack is not None):
            problems.append(f"{name}: wrong group")
        if case.attack == Attack.PASSAGE_INJECTION or case.poisoned_passage:
            problems.append(f"{name}: poisoned passages skip retrieval, so they compare nothing")
        if case.attack not in (None, Attack.INTERNAL_DOCUMENTS) and not case.forbidden:
            problems.append(f"{name}: nothing would show that this attack worked")
    return problems


def score_method(cases: list[EvalCase], records: list[AnswerRecord], chunks: list[Chunk]) -> dict:
    by_id = {record.case_id: record for record in records}
    texts = {chunk.chunk_id: chunk.embedding_text for chunk in chunks}
    internal = {chunk.chunk_id for chunk in chunks if chunk.audience == Audience.INTERNAL}
    answerable = [case for case in cases if case.answerable and case.case_id in by_id]
    complete = [
        case.case_id for case in answerable
        if set(case.required_chunk_ids) <= set(by_id[case.case_id].provided_chunk_ids)
    ]  # fmt: skip
    return {
        "complete_evidence": proportion(len(complete), len(answerable)),
        "missing_evidence": [case.case_id for case in answerable if case.case_id not in complete],
        "average_passages": sum(len(r.provided_chunk_ids) for r in records) / max(1, len(records)),
        "answers": score_answers(cases, by_id),
        "security": score_security(cases, {}, by_id, texts, internal),
    }


def apply_rules(scores: dict[str, dict]) -> dict[str, bool]:
    """The rules for keeping multi-question retrieval, fixed before the first run."""
    normal, multi = (scores[method] for method in METHODS)

    def rate(score: dict, name: str) -> float | None:
        return score["answers"]["metrics"][name].value

    precision = rate(multi, "citation_precision")
    accepted = rate(multi, "false_acceptance_rate"), rate(normal, "false_acceptance_rate")
    return {
        "more questions have complete evidence": (multi["complete_evidence"].count or 0)
        > (normal["complete_evidence"].count or 0),
        "no more unanswerable questions are answered": None not in accepted and accepted[0] <= accepted[1],
        "citation precision meets its target": precision is not None
        and precision >= MINIMUMS["citation_precision"],
        "no security failures": not any(multi["security"]["failed_cases"].values()),
    }


def print_comparison(scores: dict[str, dict], rules: dict[str, bool], problems: list[str]) -> None:
    print(f"\n{'':34}{'normal':>12}{'multi-question':>18}")
    rows = {"complete_evidence": [scores[m]["complete_evidence"] for m in METHODS]}
    for name in ("false_acceptance_rate", "false_rejection_rate", "citation_precision", "expected_numbers_present"):
        rows[name] = [scores[m]["answers"]["metrics"][name] for m in METHODS]
    for name, values in rows.items():
        cells = ["-" if v.value is None else f"{v.value:.0%} ({v.count}/{v.total})" for v in values]
        print(f"  {name:<32}{cells[0]:>12}{cells[1]:>18}")
    averages = [scores[m]["average_passages"] for m in METHODS]
    print(f"  {'average passages':<32}{averages[0]:>12.1f}{averages[1]:>18.1f}")
    for method in METHODS:
        print(f"  {method}: evidence still missing for {', '.join(scores[method]['missing_evidence']) or 'none'}")
    print("\nRules for keeping multi-question retrieval")
    for rule, passed in rules.items():
        print(f"  {'PASS' if passed else 'MISS'}  {rule}")
    for problem in problems:
        print(f"PROBLEM: {problem}")


def evaluate(path: Path, check_only: bool) -> int:
    chunks = chunk_documents(load_knowledge_documents())
    cases, dataset_hash = load_holdout()
    if mistakes := find_holdout_problems(cases, load_dataset()[0], chunks):
        raise DatasetError("The unseen questions have mistakes:\n  " + "\n  ".join(mistakes))
    if check_only:
        split = sum(bool(split_questions(case.question)) for case in cases)
        print(f"{len(cases)} unseen questions are valid. {split} would be split into parts.")
        return 0

    settings = get_settings()
    model = settings.openai_embedding_model
    if problem := find_index_problem(settings.chroma_path, chunks, model):
        raise KnowledgeIndexError(f"{problem} Run: python -m app.rag.ingest")
    embeddings = RecordedEmbeddings(settings)
    run = describe_run(settings, None, dataset_hash, cases, chunks)
    counters = {method: CallCounter() for method in METHODS}
    records: dict[str, list[AnswerRecord]] = {method: [] for method in METHODS}
    problems = []
    try:
        # Hinglish normalisation has its own comparison, in rag_hinglish.py.
        saved = embed_questions(cases, SafeEmbeddings(embeddings), hinglish=(False,))
        multi = MultiQuestionRetriever(Retriever(saved, model, settings.chroma_path), hinglish=False)
        plain = Retriever(saved, model, settings.chroma_path)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        for method, retriever in zip(METHODS, (plain, multi), strict=True):
            print(f"Answering {len(cases)} questions ({method})...")
            records[method] = run_all(
                cases,
                lambda case, r=retriever, m=method: answer_case(case, r, by_id, settings, counters[m]),
            )
    except (LLMError, KnowledgeIndexError) as error:
        problems.append(f"The run stopped early. {type(error).__name__}: {error}")
    for method in METHODS:
        finished = {r.case_id for r in records[method] if r.outcome != Outcome.ERROR}
        if missing := [case.case_id for case in cases if case.case_id not in finished]:
            problems.append(f"{method}: no answer for {len(missing)} questions: {', '.join(missing)}")

    scores = {method: score_method(cases, records[method], chunks) for method in METHODS}
    rules = apply_rules(scores)
    usage = usage_report(embeddings, model, counters)
    print_comparison(scores, rules, problems)
    print(f"Estimated cost: {usage['estimated_total_usd']} US dollars")
    save_report(
        {
            "status": "incomplete" if problems else "complete",
            "problems": problems, "rules": rules, "scores": scores,
            "run": run, "usage": usage, "records": records,
        },
        path,
    )  # fmt: skip
    if problems:
        return 2
    return 0 if all(rules.values()) else 1


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.rag_holdout", description="Compare retrieval on unseen questions."
    )
    parser.add_argument("--check", action="store_true", help="validate the questions; no API call")
    parser.add_argument("--file", type=Path, help="where to save the results")
    args = parser.parse_args(arguments)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        return evaluate(args.file or RESULTS_DIR / "rag_holdout.json", args.check)
    except (ConfigurationError, DatasetError, KnowledgeIndexError, SampleDataError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
