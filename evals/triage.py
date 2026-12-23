"""Measure triage accuracy on labelled tickets, using the live model.

    python -m evals.triage

Runs the 30 sample tickets and the edge cases, prints a report and saves it to
evals/results/triage.json. Exits with 0 if every target is met, 1 if not, and 2
if the run could not be completed.
"""

import json
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler
from pydantic import TypeAdapter

from app.config import DATA_DIR, PROJECT_ROOT, ConfigurationError, get_settings
from app.llm import LLMConfigurationError, LLMError
from app.sample_data import load_sample_tickets
from app.schemas import Intent, Sentiment, StrictModel, Ticket, TriageResult, Urgency
from app.triage import create_classifier

RESULTS_PATH = PROJECT_ROOT / "evals" / "results" / "triage.json"

# Chosen before the first live run. Missing a critical ticket or reading the
# wrong order ID can cause real harm, so those two allow no errors.
TARGETS = {
    "intent_accuracy": 0.90,
    "urgency_accuracy": 0.85,
    "sentiment_accuracy": 0.85,
    "order_id_accuracy": 1.00,
    "critical_recall": 1.00,
}


class ExpectedLabels(StrictModel):
    """Correct labels. None means the label is open to debate and is not scored."""

    primary_intent: Intent
    secondary_intents: list[Intent] | None = None
    urgency: Urgency | None = None
    sentiment: Sentiment | None = None
    order_ids: list[str]


class Case(StrictModel):
    case_id: str
    tests: str
    subject: str = ""
    body: str
    expected: ExpectedLabels


class Outcome(StrictModel):
    case: Case
    result: TriageResult | None  # None if the call failed
    error: str | None = None

    def mistakes(self) -> list[str]:
        if self.result is None:
            return [f"failed: {self.error}"]
        return [
            f"{name}: expected {_text(expected)}, got {_text(actual)}"
            for name, expected, actual in self._comparisons()
            if expected != actual
        ]

    def is_correct(self, field: str) -> bool | None:
        """True or False, or None if this field is not scored for this case."""
        expected = self._expected(field)
        if expected is None:
            return None
        return self.result is not None and self._actual(field) == expected

    def _comparisons(self) -> Iterable[tuple[str, object, object]]:
        for field in ExpectedLabels.model_fields:
            if (expected := self._expected(field)) is not None:
                yield field, expected, self._actual(field)

    def _expected(self, field: str) -> object:
        value = getattr(self.case.expected, field)
        return set(value) if isinstance(value, list) else value

    def _actual(self, field: str) -> object:
        source = self.result.entities if field == "order_ids" else self.result
        value = getattr(source, field)
        return set(value) if isinstance(value, list) else value


def _text(value: object) -> str:
    return (", ".join(sorted(value)) or "none") if isinstance(value, set) else str(value)


def load_cases() -> list[Case]:
    samples = [
        Case(
            case_id=ticket.ticket_id,
            tests=ticket.tests,
            subject=ticket.subject,
            body=ticket.body,
            expected=ExpectedLabels(
                primary_intent=ticket.expected.primary_intent,
                urgency=ticket.expected.urgency,
                sentiment=ticket.expected.sentiment,
                order_ids=ticket.expected.order_ids,
            ),
        )
        for ticket in load_sample_tickets()
    ]
    edge_cases = TypeAdapter(list[Case]).validate_json(
        (DATA_DIR / "triage_edge_cases.json").read_bytes()
    )
    return samples + edge_cases


def run_cases(cases: list[Case], classify: Callable[[Ticket], TriageResult]) -> list[Outcome]:
    """Classify every case. One failed ticket is recorded; a bad setup stops the run."""

    def run(case: Case) -> Outcome:
        ticket = Ticket(
            ticket_id=case.case_id, customer_email="eval@example.com", subject=case.subject, body=case.body
        )
        try:
            return Outcome(case=case, result=classify(ticket))
        except LLMConfigurationError:
            raise
        except LLMError as error:
            return Outcome(case=case, result=None, error=str(error))

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(run, case) for case in cases]
        try:
            return [future.result() for future in futures]
        except LLMConfigurationError:
            pool.shutdown(cancel_futures=True)
            raise


def score(outcomes: list[Outcome]) -> dict[str, float]:
    critical = [o for o in outcomes if o.case.expected.urgency == Urgency.CRITICAL]
    return {
        "intent_accuracy": _accuracy(outcomes, "primary_intent"),
        "intent_macro_f1": _macro_f1(outcomes),
        "secondary_intent_accuracy": _accuracy(outcomes, "secondary_intents"),
        "urgency_accuracy": _accuracy(outcomes, "urgency"),
        "critical_recall": _accuracy(critical, "urgency"),
        "sentiment_accuracy": _accuracy(outcomes, "sentiment"),
        "order_id_accuracy": _accuracy(outcomes, "order_ids"),
    }


def _accuracy(outcomes: list[Outcome], field: str) -> float:
    marks = [mark for o in outcomes if (mark := o.is_correct(field)) is not None]
    return sum(marks) / len(marks) if marks else 0.0


def _macro_f1(outcomes: list[Outcome]) -> float:
    """Average F1 over intents, so that rare intents count as much as common ones."""
    pairs = [(o.case.expected.primary_intent, o.result and o.result.primary_intent) for o in outcomes]
    scores = []
    for intent in {expected for expected, _ in pairs}:
        correct = sum(e == intent == a for e, a in pairs)
        expected_count = sum(e == intent for e, _ in pairs)
        predicted_count = sum(a == intent for _, a in pairs)
        scores.append(2 * correct / (expected_count + predicted_count))
    return sum(scores) / len(scores) if scores else 0.0


def missed_targets(metrics: dict[str, float]) -> list[str]:
    return [name for name, target in TARGETS.items() if metrics[name] < target]


def print_report(outcomes: list[Outcome], metrics: dict[str, float], model: str, usage: dict) -> None:
    print(f"Triage accuracy: {len(outcomes)} tickets, model {model}\n")
    for name, value in metrics.items():
        target = TARGETS.get(name)
        status = "" if target is None else f"target {target:.0%}  {'PASS' if value >= target else 'MISS'}"
        print(f"  {name:<27}{value:>6.1%}  {status}".rstrip())

    print("\nMistakes:")
    wrong = [(o, mistakes) for o in outcomes if (mistakes := o.mistakes())]
    for outcome, mistakes in wrong:
        print(f"  {outcome.case.case_id} ({outcome.case.tests})")
        for mistake in mistakes:
            print(f"      {mistake}")
    if not wrong:
        print("  none")

    print(f"\nTokens: {usage['input_tokens']:,} input, {usage['output_tokens']:,} output")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    counter = UsageMetadataCallbackHandler()
    try:
        settings = get_settings()
        classifier = create_classifier(settings, callbacks=[counter])
        outcomes = run_cases(load_cases(), classifier.classify)
    except (ConfigurationError, LLMConfigurationError) as error:
        print(f"Could not run the evaluation. {error}")
        return 2

    metrics = score(outcomes)
    model = settings.model_for("triage")
    usage = {
        key: sum(entry[key] for entry in counter.usage_metadata.values())
        for key in ("input_tokens", "output_tokens")
    }
    print_report(outcomes, metrics, model, usage)

    report = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "reasoning_effort": settings.reasoning_effort_for("triage"),
        "tickets": len(outcomes),
        "metrics": {name: round(value, 4) for name, value in metrics.items()},
        "targets": TARGETS,
        "usage": usage,
        "mistakes": {o.case.case_id: mistakes for o in outcomes if (mistakes := o.mistakes())},
    }
    save_report(report, RESULTS_PATH)
    return 1 if missed_targets(metrics) else 0


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved to {path}")


if __name__ == "__main__":
    sys.exit(main())
