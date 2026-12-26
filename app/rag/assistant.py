"""Answer customer questions from the public knowledge base."""

from app.config import Settings, get_settings
from app.rag.generator import AnswerGenerator, GroundedAnswer, create_generator
from app.rag.multi_question import MultiQuestionRetriever
from app.rag.retriever import Retriever, create_retriever
from app.schemas import Audience, RetrievedPassage

# One more passage than the retriever's default. A question about a swollen battery
# needed a safety rule that ranked fifth. The default stays the same because the
# retrieval benchmark is measured with it.
ANSWER_TOP_K = 5


class KnowledgeAssistant:
    """Connects retrieval to answer generation for customers."""

    def __init__(
        self, retriever: Retriever | MultiQuestionRetriever, generator: AnswerGenerator
    ):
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
        return self.answer(question, passages)

    def answer(self, question: str, passages: list[RetrievedPassage]) -> GroundedAnswer:
        """Like ask(), but from passages that were already found, so without a search.

        The generator checks again that they are public and that the answer cites them.
        """
        return self._generator.generate(question, passages)


def create_assistant(settings: Settings | None = None) -> KnowledgeAssistant:
    settings = settings or get_settings()
    # A question with several parts also gets a search for each part.
    retriever = MultiQuestionRetriever(create_retriever(settings))
    return KnowledgeAssistant(retriever, create_generator(settings))
