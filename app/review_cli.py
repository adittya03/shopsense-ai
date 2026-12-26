"""Look at and decide human reviews from the command line. Needs no API key and no network.

    python -m app.review_cli list
    python -m app.review_cli show 2
    python -m app.review_cli decide 2

To try it with sample reviews in a separate database:

    python -m app.review_cli prepare-demo
    python -m app.review_cli --demo list

In the demo, ONLY the AI answers are prewritten (see app/review_demo.py). No live AI is used.
Policy, reviews, decisions and recording are the same code as for the normal database.

This module only shows, asks and passes the answers on. app/review_decision.py checks and saves
them. Approving writes to the database. No money is paid, and nobody is contacted.

Names and reasons are asked for, and are no options of the command, because a shell keeps a
history of commands. The name is a note for the audit, not proof of identity.
"""

import argparse
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Annotated, Any, NamedTuple

from pydantic import TypeAdapter, ValidationError

from app.config import PROJECT_ROOT, get_settings
from app.database import Database, DatabaseError
from app.review import (
    ProposalView,
    ReviewView,
    format_review,
    list_reviews,
    show_review,
)
from app.review_decision import (
    ReviewRefusedError,
    ReviewSubmission,
    SubmittedDecision,
    decide_review,
)
from app.schemas import ActionType, ManualOutcome, ReviewDecision, WrittenText

DEMO_DATABASE = PROJECT_ROOT / "storage" / "review-demo.db"
DEMO_DATE = date(2026, 12, 23)  # the sample orders are from the days before

DEMO_NOTICE = """\
*** DEMO DATABASE - PREWRITTEN AI ANSWERS ***
The AI answers for these tickets were written in advance. No live AI was used.
Policy checks, reviews, decisions and recording are the real application code."""
NORMAL_NOTICE = """\
Normal database. Its proposals come from live AI answers, never from the demo."""

OUTCOMES = {
    "1": (ManualOutcome.REFERRED, "a specialist continues with it"),
    "2": (ManualOutcome.NO_REMEDY, "the customer gets nothing"),
    "3": (ManualOutcome.SETTLED_OUTSIDE, "already settled elsewhere; this item stays blocked for good"),
}

Ask = Callable[[str], str]


class Place(NamedTuple):
    """Which database is used, and the date for the business rules."""

    database: Database
    today: date
    notice: str


class StoppedError(Exception):
    """The reviewer chose to stop before saving, or the command cannot continue."""


# --- The command --------------------------------------------------------------


def main(arguments: list[str] | None = None, *, ask: Ask = input) -> int:
    """Return 0 if it worked, or 1 if it did not or nothing was saved."""
    args = _parser().parse_args(arguments)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may not default to UTF-8
    try:
        place = _demo() if args.demo or args.command == "prepare-demo" else _normal()
        print(place.notice, end="\n\n")
        if args.command == "prepare-demo":
            return _prepare_demo(place, args.follow_up)
        if args.command == "list":
            return _list(place)
        view = _find(place, args.review_id)
        print(format_review(view))
        return _decide(place, view, ask) if args.command == "decide" else 0
    except StoppedError as reason:
        print(f"\n{reason}", file=sys.stderr)
    except DatabaseError as error:
        print(f"\nThe database cannot be used: {error}", file=sys.stderr)
    except ValidationError:
        # Its text could repeat stored or typed data, so it is not shown.
        print("\nThe settings or the stored data are not valid. Nothing was saved.", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    # Accepted before and after the command. SUPPRESS keeps the second from undoing the first.
    demo = argparse.ArgumentParser(add_help=False)
    about_demo = "use the separate demo database, whose AI answers are PREWRITTEN, not live"
    demo.add_argument("--demo", action="store_true", default=argparse.SUPPRESS, help=about_demo)

    parser = argparse.ArgumentParser(
        prog="python -m app.review_cli",
        description="Look at and decide what waits for a person. Uses no AI and pays no money.",
    )
    parser.add_argument("--demo", action="store_true", help=about_demo)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("list", parents=[demo], help="list the open reviews")
    for name, text in (("show", "show one review"), ("decide", "show one review and decide it")):
        command = commands.add_parser(name, parents=[demo], help=text)
        command.add_argument("review_id", type=int, metavar="NUMBER", help="the number from the list")
    prepare = commands.add_parser(
        "prepare-demo",
        parents=[demo],
        help="create the demo database again, or add a ticket to it",
        description="Create storage/review-demo.db again with sample reviews. Earlier demo "
        "decisions are lost. The AI answers are PREWRITTEN: no live AI is used. The normal "
        "database is not touched.",
    )
    prepare.add_argument(
        "--follow-up",
        action="store_true",
        help="keep the demo database, and add a second request for the lamps of SS-1056",
    )
    return parser


# --- Which database -----------------------------------------------------------


def _normal() -> Place:
    settings = get_settings()
    if _is_same_file(settings.database_path, DEMO_DATABASE):
        raise StoppedError("DATABASE_PATH is the demo database. Correct it, or use --demo.")
    return Place(Database(settings.database_path), settings.today, NORMAL_NOTICE)


def _demo() -> Place:
    """Never the normal database, also not under another name."""
    if _is_same_file(get_settings().database_path, DEMO_DATABASE):
        raise StoppedError(
            "DATABASE_PATH is the demo database, so the two are not separate. Correct it first."
        )
    return Place(Database(DEMO_DATABASE), DEMO_DATE, DEMO_NOTICE)


def _is_same_file(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return first.samefile(second)  # also through a link
    return first.resolve() == second.resolve()


def _prepare_demo(place: Place, follow_up: bool) -> int:
    from app import review_demo  # loads the agent's code, which nothing else here needs

    if follow_up:
        _check_demo_exists(place)
        results = [review_demo.add_follow_up(place.database, today=place.today)]
    else:
        results = review_demo.prepare_demo(place.database, today=place.today)
        print(f"Created {place.database.path}")
    for result in results:
        for record in result.records:
            if record.action_type == ActionType.ESCALATION:
                state = "closed" if record.status == "completed" else "waits for a person"
                what = f"review {record.action_id} {state}"
            else:
                what = f"{record.action_type} of ₹{record.amount_inr:,} recorded automatically"
            again = " (was already there)" if result.already_recorded else ""
            print(f"  Ticket {record.ticket_id}: {what}{again}")
        if not result.records:
            print(f"  Ticket {result.ticket_id}: nothing to record")
    print("\nNext: python -m app.review_cli --demo list")
    return 0


def _check_demo_exists(place: Place) -> None:
    if place.notice == DEMO_NOTICE and not place.database.path.exists():
        raise StoppedError("There is no demo yet. Run: python -m app.review_cli prepare-demo")


# --- Looking ------------------------------------------------------------------


def _list(place: Place) -> int:
    _check_demo_exists(place)
    found = list_reviews(place.database)
    if not found.open_reviews:
        print("No review is waiting.")
    for review in found.open_reviews:
        print(
            f"REVIEW {review.review_id} · ticket {_plain(review.ticket_id)} · "
            f"{', '.join(review.order_ids) or 'no known order'} · {review.proposals} proposal(s) · "
            f"since {review.opened_at:%Y-%m-%d %H:%M} UTC\n    {_plain(review.opened_because)}"
        )
        if review.evidence_problems:
            print("    The evidence has problems, so nothing in it can be approved.")
    if found.escalations_without_review:
        print("\nOlder escalations without a review. They cannot be decided with this command:")
    for escalation in found.escalations_without_review:
        print(
            f"  action {escalation.action_id} · ticket {_plain(escalation.ticket_id)} · "
            f"{escalation.order_id or 'no linked order'}"
        )
    return 0


def _find(place: Place, review_id: int) -> ReviewView:
    _check_demo_exists(place)
    view = show_review(review_id, database=place.database, today=place.today)
    if view is None:
        raise StoppedError(f"There is no review {review_id}.")
    return view


# --- Deciding -----------------------------------------------------------------


def _decide(place: Place, view: ReviewView, ask: Ask) -> int:
    if view.review.closed_at:
        raise StoppedError("This review is already closed, so there is nothing to decide.")
    # So that answers are not piped in by accident. It is no protection against an attacker.
    if ask is input and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise StoppedError("A person must answer in a terminal. Nothing was saved.")
    try:
        submission = _ask_everything(view, ask)
    except (KeyboardInterrupt, EOFError):
        raise StoppedError("Stopped. Nothing was saved.") from None

    look = f"python -m app.review_cli {'--demo ' * (place.notice == DEMO_NOTICE)}show {submission.review_id}"
    try:
        result = decide_review(submission, database=place.database, today=place.today)
    except ReviewRefusedError as refusal:
        raise StoppedError(f"NOTHING WAS SAVED. {refusal}\nLook again: {look}") from None
    except DatabaseError as error:
        raise StoppedError(f"NOTHING WAS SAVED. {error}") from None
    except KeyboardInterrupt:
        raise StoppedError(f"Interrupted while saving. See whether it was saved: {look}") from None
    print("\nALREADY SAVED BEFORE\n" if result.already_decided else "\nSAVED\n")
    print(format_review(result.view))
    return 0


def _ask_everything(view: ReviewView, ask: Ask) -> ReviewSubmission:
    print(
        "\n--- YOUR DECISION ---\n"
        "Your name is stored as a note. It does not prove who you are.\n"
        "Press Ctrl+C at any time to stop without saving."
    )
    name = _ask_text(ask, "Your name: ", _reviewer_name())
    answers: dict[str, Any] = {}
    if view.proposals:
        answers["decisions"] = [_ask_about(proposal, ask) for proposal in view.proposals]
    else:
        print("\nThere is no proposal, so the whole review gets one outcome.")
        answers |= {"outcome": _ask_outcome(ask), "reason": _ask_text(ask, "Reason: ")}

    submission = ReviewSubmission(
        review_id=view.review.review_id,
        reviewer_name=name,
        fingerprint=view.fingerprint,  # of exactly what was shown above
        **answers,
    )
    print("\n--- PLEASE CHECK ---")
    print("\n".join(_summary(view, submission)))
    if ask('Type "yes" to save this. It cannot be changed later: ').strip().lower() != "yes":
        raise StoppedError("Not confirmed. Nothing was saved.")
    return submission


def _ask_about(proposal: ProposalView, ask: Ask) -> SubmittedDecision:
    """Ask what to do with one proposal. Whether it is permitted is decided when saving."""
    print(f"\nProposal {proposal.position}: {_title(proposal)}")
    can_be_approved = proposal.could_be_approved or proposal.needs_reconsideration
    if not can_be_approved:
        print("It cannot be approved. The reasons are shown above.")
    choices = {"r": ReviewDecision.REJECTED, "m": ReviewDecision.HANDLED_MANUALLY}
    if can_be_approved:
        choices = {"a": ReviewDecision.APPROVED} | choices
    question = "a = approve, " * can_be_approved + "r = reject, m = handle manually, q = quit: "
    answer = _ask_choice(ask, question, [*choices, "q"])
    if answer == "q":
        raise StoppedError("Stopped. Nothing was saved.")

    given: dict[str, Any] = {"position": proposal.position, "decision": choices[answer]}
    if answer == "m":
        given["outcome"] = _ask_outcome(ask)
    given["reason"] = _ask_text(ask, "Reason for your decision: ")
    if answer == "a" and proposal.needs_reconsideration:
        print("A person decided against this before, as shown above.")
        given["reconsiders_review_id"] = _ask_number(ask, "Number of the review that you reconsider: ")
        given["reconsideration_reason"] = _ask_text(ask, "What is different now? ")
    return SubmittedDecision(**given)


def _summary(view: ReviewView, submission: ReviewSubmission) -> list[str]:
    if submission.outcome:
        return [f"The whole review: {submission.outcome}", "No action will be recorded."]
    lines = []
    for proposal, decision in zip(view.proposals, submission.decisions, strict=True):
        lines.append(f"Proposal {proposal.position}: {decision.decision.upper()} · {_title(proposal)}")
        if decision.outcome:
            lines[-1] += f" · {decision.outcome}"
    if any(decision.decision == ReviewDecision.APPROVED for decision in submission.decisions):
        lines.append("What is approved will be written to the database. No money is paid.")
    else:
        lines.append("No action will be recorded.")
    return lines


def _title(proposal: ProposalView) -> str:
    """The amount is from policy. The reviewer cannot change it."""
    about = [proposal.order_id or "unclear order", ", ".join(proposal.affected_skus)]
    amount = f" · ₹{proposal.amount_inr:,}" if proposal.amount_inr else ""
    return f"{proposal.action_type} · {' · '.join(filter(None, about))}{amount}"


# --- Questions ----------------------------------------------------------------


def _reviewer_name() -> TypeAdapter:
    """The same rules as in ReviewSubmission."""
    field = ReviewSubmission.model_fields["reviewer_name"]
    return TypeAdapter(Annotated[field.annotation, *field.metadata])


def _ask_text(ask: Ask, question: str, rules: TypeAdapter | None = None) -> str:
    rules = rules or TypeAdapter(WrittenText)
    while True:
        try:
            return rules.validate_python(ask(question))
        except ValidationError:
            print("Please write at least one letter or digit, and keep it short.")


def _ask_choice(ask: Ask, question: str, choices: list[str]) -> str:
    while (answer := ask(question).strip().lower()) not in choices:
        print(f"Please type one of: {', '.join(choices)}")
    return answer


def _ask_outcome(ask: Ask) -> ManualOutcome:
    for key, (outcome, meaning) in OUTCOMES.items():
        print(f"  {key} = {outcome}: {meaning}")
    return OUTCOMES[_ask_choice(ask, "Outcome: ", list(OUTCOMES))][0]


def _ask_number(ask: Ask, question: str) -> int:
    while not ((answer := ask(question).strip()).isascii() and answer.isdigit() and len(answer) < 10):
        print("Please type a number.")
    return int(answer)


def _plain(text: str) -> str:
    """One line, without control or invisible characters that could change the display."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


if __name__ == "__main__":
    sys.exit(main())
