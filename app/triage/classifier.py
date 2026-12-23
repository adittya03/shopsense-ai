"""Component 1: turn a customer ticket into a TriageResult."""

import json
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings, get_settings
from app.llm import create_chat_model, generate_structured
from app.schemas import Ticket, TriageResult
from app.triage.entities import clean_entities
from app.triage.prompts import build_system_prompt


class EmptyTicketError(ValueError):
    """The ticket has no text to classify."""


class TriageClassifier:
    """Classifies intent, urgency and sentiment, and extracts entities, in one call.

    One call costs less than four, and the fields can take account of each other.
    """

    def __init__(self, model: BaseChatModel, today: date):
        self._model = model
        self._system_message = SystemMessage(build_system_prompt(today))

    def classify(self, ticket: Ticket) -> TriageResult:
        """Classify one ticket.

        Raises EmptyTicketError, or an LLMError if the model call fails. No label
        is guessed on failure: the caller decides what to do with the ticket.
        """
        ticket_text = f"{ticket.subject}\n{ticket.body}"
        if not ticket_text.strip():
            raise EmptyTicketError(f"Ticket {ticket.ticket_id} has no text.")

        # JSON keeps the ticket clearly separate from the instructions. The email
        # address is left out because classification does not need it.
        content = json.dumps({"subject": ticket.subject, "body": ticket.body}, ensure_ascii=False)
        result = generate_structured(
            self._model, TriageResult, [self._system_message, HumanMessage(content)]
        )
        return self._clean(result, ticket_text)

    @staticmethod
    def _clean(result: TriageResult, ticket_text: str) -> TriageResult:
        secondary = [
            intent
            for intent in dict.fromkeys(result.secondary_intents)
            if intent != result.primary_intent
        ]
        return result.model_copy(
            update={
                "secondary_intents": secondary,
                "entities": clean_entities(result.entities, ticket_text),
                "summary": result.summary.strip(),
            }
        )


def create_classifier(settings: Settings | None = None, **model_options) -> TriageClassifier:
    settings = settings or get_settings()
    return TriageClassifier(create_chat_model("triage", settings, **model_options), settings.today)
