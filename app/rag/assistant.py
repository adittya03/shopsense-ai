"""Answer customer questions from the public knowledge base."""

from app.config import Settings, get_settings
from app.rag.generator import AnswerGenerator, GroundedAnswer, create_generator
from app.rag.retriever import Retriever, create_retriever
from app.schemas import Audience

# One more passage than the retriever's default. A question about a swollen battery
# needed a safety rule that ranked fifth. The default stays the same because the
# retrieval benchmark is measured with it.
ANSWER_TOP_K = 5


class KnowledgeAssistant:
    """Connects retrieval to answer generation for customers."""

    def __init__(self, retriever: Retriever, generator: AnswerGenerator):
        self._retriever = retriever
        self._generator = generator

    def ask(self, question: str) -> GroundedAnswer:
        """Return a checked answer with citations, or the fixed 'not found' reply.

        There is deliberately no audience option: customers are always answered
        from public documents. Raises EmptyQueryError, KnowledgeIndexError or an
        LLMError.
        """
        passages = self._retriever.search(
            question, audience=Audience.PUBLIC, top_k=ANSWER_TOP_K
        )
        return self._generator.generate(question, passages)


def create_assistant(settings: Settings | None = None) -> KnowledgeAssistant:
    settings = settings or get_settings()
    return KnowledgeAssistant(create_retriever(settings), create_generator(settings))
