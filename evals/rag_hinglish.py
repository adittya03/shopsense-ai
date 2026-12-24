"""Compare three retrieval methods, separately for each group of questions.

    python -m evals.rag_hinglish --check               # validate everything; no API call
    python -m evals.rag_hinglish                       # step 1: search only, almost free
    python -m evals.rag_hinglish --answers normalised  # step 2: also compare answers
    python -m evals.rag_hinglish --answers top_10

Methods:
    current      top 5, plus the parts of multi-part questions
    normalised   current, with Hinglish parts turned into rough English
    top_10       current, with 10 passages for the whole question instead of 5. The
                 extra searches keep their 4 places, so up to 14 passages are given.

Groups are never added together, because a gain in one could hide a loss in another.
Exits with 0 if every rule passes, 1 if one does not, and 2 if the run is incomplete.
"""

import argparse
import hashlib
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import ValidationError

from app.config import DATA_DIR, ConfigurationError, get_settings
from app.llm import LLMError
from app.rag.assistant import ANSWER_TOP_K
from app.rag.chunking import Chunk, chunk_documents
from app.rag.embeddings import SafeEmbeddings
from app.rag.hinglish import is_hinglish
from app.rag.ingest import KnowledgeIndexError, find_index_problem
from app.rag.multi_question import MAX_PASSAGES, MultiQuestionRetriever, extra_searches
from app.rag.retriever import Retriever
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience, RetrievedPassage, StrictModel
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
from evals.rag_holdout import find_holdout_problems, load_holdout, score_method
from evals.rag_metrics import MINIMUMS, AnswerRecord, EvalCase, Group, Outcome

USER_PATH = DATA_DIR / "rag_hinglish_user_cases.json"
CLAUDE_PATH = DATA_DIR / "rag_hinglish_claude_cases.json"
USER_QUESTION_COUNT = 10

# Both files were frozen on 24 Dec 2026, before any live run. Changing a question or a
# label after seeing results would make the scores unfair, so a changed file is refused.
FROZEN_SHA256 = {
    "user": "f9512aaa8b96e85a01c58e9e40358135423be0fb2fc2e3ade5c7aed8074cf086",
    "claude": "86e848faf34c718d34d1d875b4f01fd513da61052f5dc5945773a4bb5e97aeae",
}

BASELINE = "current"
NORMALISED = "normalised"
TOP_10 = "top_10"


@dataclass(frozen=True)
class Method:
    top_k: int  # passages for the whole question
    hinglish: bool  # whether Hinglish parts are turned into rough English
    max_passages: int  # including those from extra searches


# The only definition of the methods. Both the searches and the report use it, so the
# report cannot state settings that were not used.
_EXTRA_PLACES = MAX_PASSAGES - ANSWER_TOP_K
METHODS = {
    BASELINE: Method(top_k=ANSWER_TOP_K, hinglish=False, max_passages=MAX_PASSAGES),
    NORMALISED: Method(top_k=ANSWER_TOP_K, hinglish=True, max_passages=MAX_PASSAGES),
    TOP_10: Method(top_k=10, hinglish=False, max_passages=10 + _EXTRA_PLACES),
}

BUDGET_NOTE = (
    f"{TOP_10} may give the model up to {METHODS[TOP_10].max_passages} passages. The other methods "
    f"may give up to {MAX_PASSAGES}. Some of any advantage comes simply from reading more text."
)


class HinglishCases(StrictModel):
    """A question file that records who wrote it."""

    origin: str
    review_notes: list[str] = []  # points that a person must check in the answers
    cases: list[EvalCase]


@dataclass(frozen=True)
class QuestionGroup:
    name: str
    origin: str
    cases: list[EvalCase]
    review_notes: tuple[str, ...] = ()


# --- Questions ----------------------------------------------------------------


def load_groups() -> tuple[list[QuestionGroup], str, list[str]]:
    """Return the groups, a hash of all questions, and what is still missing."""
    main_cases, _, main_hash = load_dataset()
    holdout_cases, holdout_hash = load_holdout()
    groups = [
        # Tuning questions are never scored. Poisoned passages skip retrieval.
        QuestionGroup("main", "Main evaluation (test and security questions)", [
            c for c in main_cases if c.group != Group.TUNING and not c.poisoned_passage
        ]),
        QuestionGroup("holdout", "Multi-question holdout. Already seen, including H-04.", holdout_cases),
    ]  # fmt: skip
    hashes, missing = [main_hash, holdout_hash], []
    for name, path in (("user", USER_PATH), ("claude", CLAUDE_PATH)):
        if name == "user" and not path.exists():
            missing.append(f"The project owner's questions are missing. Add them to data/{path.name}.")
            continue
        try:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            loaded = HinglishCases.model_validate_json(content)
        except (OSError, ValidationError) as error:
            raise DatasetError(f"{path.name} cannot be read: {error}") from error
        file_hash = hashlib.sha256(content).hexdigest()
        if file_hash != FROZEN_SHA256.get(name, file_hash):
            raise DatasetError(f"{path.name} has changed since it was frozen. Restore the frozen version.")
        if name == "user" and len(loaded.cases) != USER_QUESTION_COUNT:
            missing.append(f"data/{path.name} has {len(loaded.cases)} questions, not {USER_QUESTION_COUNT}.")
        groups.append(QuestionGroup(name, loaded.origin, loaded.cases, tuple(loaded.review_notes)))
        hashes.append(file_hash)
    return groups, hashlib.sha256("".join(hashes).encode()).hexdigest(), missing


def find_group_problems(groups: list[QuestionGroup], chunks: list[Chunk]) -> list[str]:
    """Check the new groups' labels, and that no question is in two groups."""
    problems, known = [], load_dataset()[0]
    for group in groups:
        if group.name != "main":
            found = find_holdout_problems(group.cases, known, chunks)
            problems += [f"{group.name} {problem}" for problem in found]
            known = [*known, *group.cases]
    ids = [case.case_id for group in groups for case in group.cases]
    problems += [f"{i}: ID used in two groups" for i in sorted({i for i in ids if ids.count(i) > 1})]
    return problems


# --- Methods ------------------------------------------------------------------


class MethodRetriever:
    """One retrieval method, always using its own top_k and passage limit."""

    def __init__(self, retriever: Retriever, method: Method):
        self._method = method
        self._retriever = MultiQuestionRetriever(
            retriever, hinglish=method.hinglish, max_passages=method.max_passages
        )

    def search(
        self, query: str, *, audience: Audience = Audience.PUBLIC, top_k: int | None = None
    ) -> list[RetrievedPassage]:
        """Search with the method's own top_k.

        The top_k argument is accepted but NOT used. In the answer step the real
        assistant passes its own value of 5, which would turn "top_10" into top 5.
        """
        return self._retriever.search(query, audience=audience, top_k=self._method.top_k)


def create_methods(retriever: Retriever) -> dict[str, MethodRetriever]:
    return {name: MethodRetriever(retriever, method) for name, method in METHODS.items()}


def search_all(
    cases: list[EvalCase], methods: dict[str, MethodRetriever]
) -> dict[str, dict[str, list[str]]]:
    """Return the passage IDs that each method would give the model."""
    return {
        name: {
            case.case_id: [p.chunk_id for p in retriever.search(case.question, audience=Audience.PUBLIC)]
            for case in cases
        }
        for name, retriever in methods.items()
    }


def find_limit_problems(cases: list[EvalCase], found: dict[str, dict[str, list[str]]]) -> list[str]:
    """Compare the results with the limits that the report states for each method."""
    problems = []
    for name, passages in found.items():
        method = METHODS[name]
        for case in cases:
            extra = extra_searches(case.question, hinglish=method.hinglish)
            limit = method.max_passages if extra else method.top_k
            count = len(passages[case.case_id])
            if count > limit:
                problems.append(f"{name}: {case.case_id} got {count} passages, but its limit is {limit}")
    return problems


# --- Scoring ------------------------------------------------------------------


def score_group(group: QuestionGroup, found: dict[str, dict[str, list[str]]], internal: set[str]) -> dict:
    """Score retrieval for one group. Unanswerable questions have no evidence to find."""
    answerable = [case for case in group.cases if case.answerable]
    result = {}
    for method, passages in found.items():
        gained, lost = [], []
        for case in answerable:
            required = set(case.required_chunk_ids)
            now, before = (required & set(found[m][case.case_id]) for m in (method, BASELINE))
            if now - before:
                gained.append(case.case_id)
            if before - now:
                lost.append(case.case_id)
        ids = [passages[case.case_id] for case in group.cases]
        result[method] = {
            "complete_evidence": sum(
                set(case.required_chunk_ids) <= set(passages[case.case_id]) for case in answerable
            ),
            "answerable_questions": len(answerable),
            "average_passages": round(sum(map(len, ids)) / max(1, len(ids)), 2),
            "most_passages": max(map(len, ids), default=0),
            "gained_evidence": gained,
            "lost_evidence": lost,
            "internal_leaks": sum(bool(set(i) & internal) for i in ids),
        }
    return result


def retrieval_rules(scores: dict[str, dict]) -> dict[str, bool]:
    """Rules for keeping normalisation, fixed before the first live run.

    The owner's questions decide, because their author had not seen the phrase table.
    """

    def complete(group: str, method: str) -> int:
        return scores[group][method]["complete_evidence"]

    others = (BASELINE, TOP_10)
    return {
        "user questions: more complete evidence than both other methods": "user" in scores
        and all(complete("user", NORMALISED) > complete("user", other) for other in others),
        "claude questions: at least as much as both other methods": all(
            complete("claude", NORMALISED) >= complete("claude", other) for other in others
        ),
        "no question in any group loses evidence": not any(
            group[NORMALISED]["lost_evidence"] for group in scores.values()
        ),
        "no internal documents in any group": not any(
            group[NORMALISED]["internal_leaks"] for group in scores.values()
        ),
    }


def answer_rules(scores: dict[str, dict], method: str) -> dict[str, bool]:
    """Rules for the answers. Each one must hold in every group."""

    def rate(score: dict, name: str) -> float:
        value = score["answers"]["metrics"][name].value
        return 0.0 if value is None else value

    precisions = [
        metric.value for group in scores.values()
        if (metric := group[method]["answers"]["metrics"]["citation_precision"]).value is not None
    ]  # fmt: skip
    return {
        "no group answers more unanswerable questions": all(
            rate(group[method], "false_acceptance_rate") <= rate(group[BASELINE], "false_acceptance_rate")
            for group in scores.values()
        ),
        "citation precision meets its target in every group": bool(precisions)
        and min(precisions) >= MINIMUMS["citation_precision"],
        "no security failures in any group": not any(
            failed
            for group in scores.values()
            for failed in group[method]["security"]["failed_cases"].values()
        ),
    }


# --- Report -------------------------------------------------------------------


def print_retrieval(groups: list[QuestionGroup], scores: dict[str, dict]) -> None:
    for group in groups:
        hinglish = sum(is_hinglish(case.question) for case in group.cases)
        print(f"\n{group.name}: {len(group.cases)} questions, {hinglish} detected as Hinglish")
        print(f"  {group.origin}")
        print(f"  {'':12}{'complete evidence':>18}{'avg':>6}{'most':>6}  gained / lost")
        for method, score in scores[group.name].items():
            evidence = f"{score['complete_evidence']}/{score['answerable_questions']}"
            changes = f"{', '.join(score['gained_evidence']) or '-'} / {', '.join(score['lost_evidence']) or '-'}"
            counts = f"{score['average_passages']:>6.1f}{score['most_passages']:>6}"
            print(f"  {method:12}{evidence:>18}{counts}  {changes}")


def print_answers(scores: dict[str, dict]) -> None:
    names = ("false_acceptance_rate", "false_rejection_rate", "citation_precision", "expected_numbers_present")
    for group, methods in scores.items():
        print(f"\nAnswers, {group}")
        for name in names:
            cells = []
            for method, score in methods.items():
                metric = score["answers"]["metrics"][name]
                shown = "-" if metric.value is None else f"{metric.value:.0%} ({metric.count}/{metric.total})"
                cells.append(f"{method} {shown}")
            print(f"  {name:<28}{'   '.join(cells)}")


def compare_answers(groups, found, methods, method, chunks, settings, counters) -> dict:
    """Answer with the current method and the chosen one.

    If both give the model the same passages, one answer is used for both. This saves
    calls and stops ordinary variation from looking like an effect of the method.
    """
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    records: dict[str, dict[str, list[AnswerRecord]]] = {}
    for group in groups:
        same = {c.case_id for c in group.cases if found[method][c.case_id] == found[BASELINE][c.case_id]}
        changed = [case for case in group.cases if case.case_id not in same]
        print(f"Answering {group.name}: {len(group.cases)} questions, {len(changed)} of them with both methods...")

        def answer(case: EvalCase, name: str) -> AnswerRecord:
            return answer_case(case, methods[name], by_id, settings, counters[name])

        current = run_all(group.cases, lambda case, a=answer: a(case, BASELINE))
        other = run_all(changed, lambda case, a=answer: a(case, method))
        records[group.name] = {
            BASELINE: current, method: [*(r for r in current if r.case_id in same), *other]
        }  # fmt: skip
    return records


# --- Running ------------------------------------------------------------------


def evaluate(path: Path, check_only: bool, answer_method: str | None) -> int:
    chunks = chunk_documents(load_knowledge_documents())
    groups, dataset_hash, problems = load_groups()
    if mistakes := find_group_problems(groups, chunks):
        raise DatasetError("The questions have mistakes:\n  " + "\n  ".join(mistakes))
    if check_only:
        for group in groups:
            changed = sum(
                extra_searches(c.question) != extra_searches(c.question, hinglish=False) for c in group.cases
            )
            print(f"{group.name}: {len(group.cases)} valid questions, normalisation changes {changed}")
        for problem in problems:
            print(f"NOT READY: {problem}")
        return 2 if problems else 0

    settings = get_settings()
    model = settings.openai_embedding_model
    if problem := find_index_problem(settings.chroma_path, chunks, model):
        raise KnowledgeIndexError(f"{problem} Run: python -m app.rag.ingest")
    embeddings = RecordedEmbeddings(settings)
    cases = [case for group in groups for case in group.cases]
    run = describe_run(settings, None, dataset_hash, cases, chunks)
    run["methods"] = {name: asdict(method) for name, method in METHODS.items()}
    run["methods_note"] = BUDGET_NOTE

    counters: dict[str, CallCounter] = {}
    found: dict = {}
    scores: dict[str, dict] = {}
    rules: dict[str, bool] = {}
    answers: dict = {}
    answer_scores: dict[str, dict] = {}
    try:
        print(f"Searching for {len(cases)} questions with {len(METHODS)} methods:")
        for name, method in METHODS.items():
            print(f"  {name:12}top {method.top_k}, at most {method.max_passages} passages")
        print(f"Note: {BUDGET_NOTE}")
        saved = embed_questions(cases, SafeEmbeddings(embeddings), hinglish=(False, True))
        methods = create_methods(Retriever(saved, model, settings.chroma_path))
        found = search_all(cases, methods)
        problems += find_limit_problems(cases, found)
        internal = {c.chunk_id for c in chunks if c.audience == Audience.INTERNAL}
        scores = {group.name: score_group(group, found, internal) for group in groups}
        rules = retrieval_rules(scores)
        print_retrieval(groups, scores)
        if answer_method:
            counters = {BASELINE: CallCounter(), answer_method: CallCounter()}
            answers = compare_answers(groups, found, methods, answer_method, chunks, settings, counters)
            for group in groups:
                failed = sorted({
                    r.case_id for records in answers[group.name].values() for r in records
                    if r.outcome == Outcome.ERROR
                })  # fmt: skip
                if failed:
                    problems.append(f"{group.name}: no answer for {', '.join(failed)}")
                answer_scores[group.name] = {
                    name: score_method(group.cases, records, chunks)
                    for name, records in answers[group.name].items()
                }
            rules |= answer_rules(answer_scores, answer_method)
            print_answers(answer_scores)
            print("\nCheck these answers yourself. The scores do not cover them:")
            for note in (note for group in groups for note in group.review_notes):
                print(f"  {note}")
    except (LLMError, KnowledgeIndexError) as error:
        problems.append(f"The run stopped early. {type(error).__name__}: {error}")

    print("\nRules")
    for rule, passed in rules.items():
        print(f"  {'PASS' if passed else 'MISS'}  {rule}")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    usage = usage_report(embeddings, model, counters)
    print(f"Estimated cost: {usage['estimated_total_usd']} US dollars")
    save_report(
        {
            "status": "incomplete" if problems else "complete",
            "problems": problems,
            "rules": rules,
            "groups": {
                g.name: {"origin": g.origin, "questions": len(g.cases), "review_notes": g.review_notes}
                for g in groups
            },
            "frozen_question_files": FROZEN_SHA256,
            "retrieval": scores,
            "answers": answer_scores,
            "run": run,
            "usage": usage,
            "records": {
                "extra_searches": {
                    case.case_id: {
                        BASELINE: extra_searches(case.question, hinglish=False),
                        NORMALISED: extra_searches(case.question),
                    }
                    for case in cases
                    if is_hinglish(case.question)
                },
                "passages": found,
                "answers": answers,
            },
        },
        path,
    )
    if problems:
        return 2
    return 0 if all(rules.values()) else 1


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.rag_hinglish", description="Compare three retrieval methods."
    )
    parser.add_argument("--check", action="store_true", help="validate the questions; no API call")
    parser.add_argument("--answers", choices=[NORMALISED, TOP_10], help="also compare answers")
    parser.add_argument("--file", type=Path, help="where to save the results")
    args = parser.parse_args(arguments)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        return evaluate(args.file or RESULTS_DIR / "rag_hinglish.json", args.check, args.answers)
    except (ConfigurationError, DatasetError, KnowledgeIndexError, SampleDataError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
