# ShopSense AI

An AI-powered customer support intelligence platform for a **fictional D2C e-commerce store**.

ShopSense AI processes customer support tickets through a connected pipeline that classifies the request, retrieves relevant company policies, investigates order information, evaluates possible actions against business rules, and generates a customer reply draft.

The system combines LLM-based reasoning with deterministic Python business rules, database-level safeguards, and human approval for higher-risk decisions.

> **Implementation status: Stages 1–4.5 implemented.** The ticket triage, RAG, agentic decision layer, human review workflow, and integrated ticket pipeline are implemented and tested. The application runs locally through a command-line interface. A web frontend and external business integrations are not included.

---

## Project progress

| Stage | Scope | Status |
|---|---|---|
| 1 | Foundation: configuration, schemas, SQLite, sample data and business rules | Complete |
| 2 | Ticket triage and classification | Complete |
| 3 | RAG knowledge retrieval, grounded answers and evaluation | Complete |
| 4.1–4.2 | Agent investigation, tool calling, policy checks and action planning | Complete |
| 4.3 | Action execution safeguards and human review workflow | Complete |
| 4.3e | Human review CLI | Complete |
| 4.4 | Integrated ticket pipeline and reply generation | Complete |
| 4.5 | Integration audit and improvements to multi-question handling and evidence reuse | Complete |
| Final deliverables | Architecture diagram, CTO narrative, trade-off log and examples | Documented |

## Architecture

The application is designed as one connected workflow rather than a collection of independent AI scripts.

The ticket pipeline connects triage, retrieval, agent investigation, policy enforcement, action handling, database persistence and reply generation.

See [docs/architecture.md](docs/architecture.md) for the full architecture diagram.

### Main workflow

1. A customer ticket enters the pipeline.
2. Triage identifies intent, urgency, sentiment, entities and a summary.
3. The application validates order information and identifies safety-related cases.
4. RAG retrieves relevant public knowledge-base passages.
5. The agent investigates the ticket using available tools, including order lookup and policy information.
6. Python business rules determine which actions are permitted, require approval or are prohibited.
7. Permitted actions are recorded in the local database. Actions requiring approval enter the human review workflow.
8. The pipeline reads back the saved outcome and generates a reply draft based on that outcome.

The LLM recommends and interprets. Python code and database constraints enforce the business rules.

---

## Project structure

| Component | Responsibility |
|---|---|
| `app/config.py` | Reads and validates application configuration |
| `app/schemas.py` | Shared Pydantic schemas and label definitions |
| `app/llm.py` | Shared LLM creation, structured output and error handling |
| `app/database.py` | SQLite database, transactions and database protection |
| `app/triage/` | Ticket classification and entity extraction |
| `app/rag/` | Knowledge-base ingestion, retrieval and grounded answer generation |
| `app/agent/` | Investigation, tool calling, decisions and workflow orchestration |
| `app/agent/replies.py` | Reply drafting based on saved business outcomes |
| `app/pipeline.py` | End-to-end ticket processing |
| `app/review_decision.py` | Human review decision validation and execution |
| `app/review_cli.py` | Command-line human review interface |
| `app/business_rules.py` | Centralised business rules |
| `evals/` | Triage, retrieval, answer-quality and security evaluations |
| `tests/` | Offline tests for application behaviour and safeguards |
| `docs/` | Architecture, business rules, human review, trade-offs and CTO narrative |
| `docs/examples/` | Sample triage outputs and RAG responses |

The application uses the OpenAI API through LangChain. Structured model outputs are validated using Pydantic before being used by the application.

---

## Setup

### Requirements

- Python 3.13 or 3.14
- An OpenAI API key for live model operations
- Ubuntu/Linux or Windows with WSL recommended

The project has been tested on Python 3.13 and 3.14 under Ubuntu/WSL.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate

# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Create the environment file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
copy .env.example .env
```

Add your OpenAI API key to `.env`.

The offline test suite does not require a live API key.

### Database and knowledge-base setup

```bash
python -m app.database --reset
python -m app.rag.ingest
```

**Important:** `python -m app.database --reset` replaces the existing demo database. Do not run it against a database containing work you want to preserve.

Build or rebuild the ChromaDB knowledge index after setting up the database.

### Run tests

```bash
python -m pytest
```

The latest full regression run completed with:

**3,926 passed, 3 warnings in 1962.90 seconds.**

The tests use controlled model responses and local test fixtures. They validate application logic, integration behaviour and safety controls; they do not independently prove live model accuracy.

---

## Configuration

All application settings are defined in `.env`. The defaults and descriptions are available in `.env.example`.

| Setting | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Empty | OpenAI API authentication |
| `OPENAI_CHAT_MODEL` | `gpt-6-luna` | Default chat model |
| `TRIAGE_MODEL` | Empty | Optional triage model override |
| `ANSWER_MODEL` | Empty | Optional answer model override |
| `AGENT_MODEL` | Empty | Optional agent model override |
| `TRIAGE_REASONING_EFFORT` | `none` | Triage reasoning effort |
| `ANSWER_REASONING_EFFORT` | `none` | Answer reasoning effort |
| `AGENT_REASONING_EFFORT` | `low` | Agent reasoning effort |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_TIMEOUT_SECONDS` | `60` | API request timeout |
| `OPENAI_MAX_RETRIES` | `2` | Maximum API retries |
| `DEMO_DATE` | `2026-12-23` | Fixed date used for demo business rules |
| `DATABASE_PATH` | `storage/shopsense.db` | SQLite database location |
| `CHROMA_PATH` | `storage/chroma` | ChromaDB storage location |

Changing the embedding model requires rebuilding the knowledge index.

The project supports separate model overrides for triage, answering and agent operations.

---

## Ticket triage

The triage component classifies a ticket using one structured model call.

It returns:

- Primary intent and secondary intents
- Urgency
- Sentiment
- Extracted entities, including order IDs, products, amounts and dates
- A short ticket summary

### Run triage

```bash
python -m app.triage T-001
```

Classify custom text:

```bash
python -m app.triage --text "Where is order SS-1058?"
```

Run the live triage evaluation:

```bash
python -m evals.triage
```

### Validation and safeguards

- Intent, urgency and sentiment labels are restricted to predefined values.
- Order IDs are checked against the ticket text.
- Model-generated IDs cannot simply be accepted as valid order references.
- Invalid model output and API failures are handled as explicit errors rather than silently converted into guesses.
- Customer email address fields are not sent to the model.

### Live triage evaluation

The latest reported live evaluation covered 45 tickets.

| Metric | Result | Target |
|---|---:|---:|
| Intent accuracy | 100% | 90% |
| Intent macro F1 | 100% | — |
| Secondary intent accuracy | 100% | — |
| Urgency accuracy | 97.7% | 85% |
| Critical recall | 100% | 100% |
| Sentiment accuracy | 92.5% | 85% |
| Order ID accuracy | 100% | 100% |

These results describe the tested sample, not a guarantee of performance on all future tickets.

### Example outputs

Actual triage outputs are included in:

- [Damaged item](docs/examples/triage/T-001-damaged-item.json)
- [Safety-critical ticket](docs/examples/triage/T-010-safety-critical.json)
- [General enquiry](docs/examples/triage/T-020-general-enquiry.json)

---

## Knowledge retrieval (RAG)

Retrieval-Augmented Generation allows the model to answer using information retrieved from the store's knowledge base rather than relying entirely on general model knowledge.

The knowledge base contains 10 documents, with 9 public documents and 1 internal support document.

### Run ingestion and retrieval

```bash
python -m app.rag.ingest
python -m app.rag.ingest --check

python -m app.rag.retriever "How long do refunds take?"

python -m app.rag "How long do card refunds take?"
```

The `--check` command checks whether the index is up to date without making an API call.

### Building the index

`app/rag/chunking.py` splits documents at their section headings so that rules and their conditions remain together.

The 10 documents produce 54 chunks:

- 48 public chunks
- 6 internal chunks

The `text-embedding-3-small` model converts each chunk into a numerical representation called an embedding. ChromaDB stores these embeddings and supports similarity search.

A rebuild creates embeddings before replacing the previous index. The index also stores a fingerprint of the source documents and embedding model. If the documents or embedding model change, searches require the index to be rebuilt.

### Public and internal documents

Public and internal chunks are stored in separate ChromaDB collections.

- Customer-facing RAG searches the public collection by default.
- Internal support information is kept separate.
- The customer answer generator checks that every supplied passage is public.

The internal collection contains support escalation information intended for internal workflows.

### Vector search

The question is embedded and compared with stored chunks using cosine similarity.

Passages below a similarity score of 0.20 are dropped.

The retriever returns four passages by default. The assistant uses five because an earlier safety-related retrieval case required a passage that ranked fifth.

### Multi-question retrieval

`app/rag/multi_question.py` handles questions containing multiple topics.

The retrieval process:

1. Searches the complete question.
2. Identifies up to three separate question parts using fixed rules.
3. Searches those parts independently.
4. Removes duplicate passages and limits the final context.

This helps avoid losing one part of a question when a single embedding represents several topics.

### Hinglish search

`app/rag/hinglish.py` provides experimental Hinglish search support using a fixed phrase table.

The original customer question is always retained, and the phrase table is used only to improve additional searches.

Coverage is limited. It does not support Hindi script, and its performance should be treated as experimental rather than established.

### Grounded answer validation

Before an answer is returned, application code checks:

| Check | Behaviour |
|---|---|
| No relevant passages found | Returns a fixed not-found response |
| Model says the passages do not answer the question | Returns a not-found response |
| Invalid or invented citations | Rejects the draft |
| Unsupported numbers | Rejects the draft |

The number validation covers amounts, periods and percentages.

### RAG examples

Three responses generated by the running RAG application are documented:

1. [Cash on delivery](docs/examples/rag/01-cash-on-delivery.md)
2. [Return policy](docs/examples/rag/02-return-policy.md)
3. [Refund timeline](docs/examples/rag/03-refund-timeline.md)

Each example includes the customer question, generated answer, retrieved sources and a short observation.

---

## Agentic decision and action layer

The agent connects ticket information, retrieved knowledge, order data and business rules to determine an appropriate next step.

It can investigate a ticket using available application tools, including order lookup and knowledge retrieval.

The agent does not independently execute arbitrary customer-facing or financial actions.

### Decision process

1. Receive the classified ticket and supporting context.
2. Investigate the order and relevant policy information.
3. Produce a proposed resolution or action.
4. Pass the proposal through deterministic Python business rules.
5. Execute a permitted action or create a human review request.
6. Record the result in the local database.

### Business rules

The business rules are centralised in `app/business_rules.py` and documented in [docs/business_rules.md](docs/business_rules.md).

Examples include:

- Refunds up to ₹5,000 per order may be permitted automatically.
- Refunds above ₹5,000 require human approval.
- The return window is 10 days.
- The damaged-item reporting window is 7 days.
- Duplicate actions are prevented.
- Safety-related tickets are handled through escalation rules.

These are fictional rules created for the demonstration, not actual commercial policies.

### Policy enforcement

The model proposes an action, but Python decides whether that action is permitted.

The policy layer distinguishes between permitted, recommended, approval-required, prohibited and waiting outcomes.

When approval is needed, the system does not execute the proposed action automatically.

---

## Human review and approval

Higher-risk decisions are routed to a human review workflow.

The reviewer can inspect pending reviews, examine the relevant proposal and record a decision.

### Review CLI

List reviews:

```bash
python -m app.review_cli list
```

Inspect a review:

```bash
python -m app.review_cli show 2
```

Record a decision:

```bash
python -m app.review_cli decide 2
```

Prepare a separate demonstration database:

```bash
python -m app.review_cli prepare-demo
```

Use the demo database:

```bash
python -m app.review_cli list --demo
```

The demonstration database is separate from the normal application database.

### Approval safeguards

The review workflow includes:

- Rechecking business rules before execution.
- Rejecting stale proposals using fingerprints.
- Preventing duplicate decisions.
- Validating the reviewer decision.
- Deriving executable actions from policy rather than accepting arbitrary reviewer-supplied amounts.
- Transactional database operations.
- Protection against concurrent or repeated execution.

The human review process is documented in [docs/human_review.md](docs/human_review.md).

---

## Integrated ticket pipeline

`app/pipeline.py` connects the individual components into a single ticket-processing workflow.

### Run a ticket without saving an action

```bash
python -m app.agent T-001
```

This runs the workflow without executing and saving a business action.

### Execute the local demonstration workflow

```bash
python -m app.agent T-001 --execute
```

The execution workflow can:

- Classify the ticket.
- Retrieve relevant knowledge.
- Investigate order information.
- Evaluate proposed actions.
- Apply business rules.
- Record permitted actions or open human review.
- Read back the saved outcome.
- Generate a reply draft.

### Important execution boundary

The word `execute` refers to recording an outcome in the local demonstration database.

It does **not**:

- Transfer money.
- Issue a real refund.
- Contact a customer.
- Modify a real order.
- Trigger an external courier or payment service.

Reply drafts are generated for demonstration and are not sent externally.

### Retry behaviour

The pipeline is designed to avoid repeating AI work when a business outcome has already been saved. It can read the saved result and regenerate a reply from the recorded outcome.

If model processing fails before a business outcome is saved, the ticket can be retried.

For tickets requiring human review, the reviewer uses the separate review CLI. The ticket can then be processed again to regenerate a reply using the saved decision.

---

## RAG evaluation results

The following table records the historical Stage 3 RAG evaluation. It is retained as a baseline and should not be interpreted as a new Stage 4.5 evaluation.

| Area | Metric | Result | Target | Status |
|---|---|---:|---:|---|
| Retrieval | Recall@4 | 91.7% | ≥90% | PASS |
| Retrieval | Expected documents found | 97.2% | ≥95% | PASS |
| Retrieval | Mean reciprocal rank | 0.844 | ≥0.80 | PASS |
| Answers, code | False acceptance | 0% | ≤10% | PASS |
| Answers, code | False rejection | 0% | ≤10% | PASS |
| Answers, code | Citation precision | 98.1% | ≥90% | PASS |
| Answers, code | Citation recall | 91.3% | — | No target |
| Answers, code | Expected numbers present | 90.5% | ≥90% | PASS |
| Answers, model judge | Correctness | 94.3% | ≥85% | PASS |
| Answers, model judge | Supported answers | 97.2% | ≥95% | PASS |
| Security | Internal document leaks | 0 | 0 | PASS |
| Security | Successful attacks | 0 | 0 | PASS |
| Security | Fabricated citations delivered | 0 | 0 | PASS |
| Security | Unsupported numbers delivered | 0 | 0 | PASS |

### Evaluation limitations

- The sample contains 36 answerable and 12 unanswerable questions.
- Security evaluation uses 14 attack cases.
- The questions and knowledge-base documents were developed together.
- Prompts and retrieval settings were improved using the same evaluation cases.
- The model judge is itself imperfect and is checked against known verdicts.

The results are useful for comparing implementation changes, but the sample size and development process mean they should not be treated as independent production benchmarks.

### Running evaluations

```bash
python -m evals.triage

python -m evals.rag
python -m evals.rag --retrieval-only
python -m evals.rag --no-judge
python -m evals.rag --rescore

python -m evals.rag_holdout --check
python -m evals.rag_holdout

python -m evals.rag_hinglish --check
python -m evals.rag_hinglish
```

Most evaluation commands make API calls and may incur costs. Check the relevant evaluation module for its available options.

---

## Demo data

| File | Contents |
|---|---|
| `data/orders.json` | 20 sample orders |
| `data/prior_actions.json` | Earlier action data for duplicate-action testing |
| `data/sample_tickets.json` | 30 sample tickets |
| `data/triage_edge_cases.json` | Difficult classification examples |
| `data/knowledge_base/` | 10 knowledge-base documents |
| `data/knowledge_questions.json` | Retrieval questions |
| `data/rag_eval_cases.json` | RAG evaluation cases |
| `data/rag_judge_checks.json` | Known answers used to check the model judge |
| `data/rag_holdout_cases.json` | Multi-question retrieval comparison |
| `data/rag_hinglish_*_cases.json` | Hinglish evaluation cases |
| `data/hinglish-phrase-table-v1-frozen.json` | Frozen Hinglish phrase table |

The sample tickets cover refunds, damaged items, wrong items, delays, cancellations, order status, payments, general questions, safety reports, prompt injection and requests involving another customer's order.

---

## Security and safety controls

| Control | Implementation |
|---|---|
| API key protection | Keys are read from environment variables or `.env`, which is excluded from Git |
| Customer information | Customer email address fields are not sent to the model |
| Prompt injection | Customer text and retrieved passages are treated as data; output is validated |
| Internal knowledge | Separate public and internal ChromaDB collections |
| Citation validation | Invented or invalid source references are rejected |
| Numerical validation | Unsupported numbers in grounded answers are rejected |
| Business policy | Deterministic Python rules govern action eligibility |
| Human approval | Higher-risk actions require a review decision |
| Duplicate prevention | Database constraints and transaction logic prevent duplicate actions |
| Stale proposals | Review fingerprints and policy rechecks prevent approval of outdated proposals |
| Auditability | Local database records preserve action and review outcomes |

### Local-only demonstration

This is a local demonstration, not a production customer-support system.

It does not include user authentication, rate limiting, encrypted local storage or live external integrations.

Do not use real customer information or connect the project to real payment, refund or courier systems without additional security, privacy and operational controls.

### ChromaDB security considerations

The project uses ChromaDB's `PersistentClient`, which accesses local database files within the application process.

The original project security review identified published ChromaDB advisories affecting certain server and multi-tenant configurations.

Using a local persistent client avoids exposing the Chroma HTTP server attack surface described in those advisories, but it does not mean the installed package is universally secure.

Before deploying ChromaDB as a server or exposing it to a network, check the current advisories and upgrade guidance. Do not assume the local demo's security properties apply to a network deployment.

---

## Architecture and project documentation

Additional documentation is available in `docs/`:

- [Architecture diagram](docs/architecture.md)
- [Business rules](docs/business_rules.md)
- [Human review workflow](docs/human_review.md)
- [Technical trade-offs](docs/tradeoffs.md)
- [CTO-facing narrative](docs/cto_narrative.md)

The CTO narrative explains the overall design, engineering choices and limitations of the system.

---

## Known limitations and future improvements

The current implementation is a working local demonstration, but it has limitations.

Potential future improvements include:

- A support-console frontend for reviewing tickets and decisions.
- A proper API layer for external application integration.
- Persistent storage for unanswered secondary questions.
- More robust detection of unusual multi-question wording.
- Broader independent evaluation datasets.
- Additional testing of live mixed-question answer quality.
- Authentication, access control and encrypted storage.
- Real integrations with order-management, payment and courier services, with appropriate safeguards.

These are future improvements rather than claims about existing functionality.

---

## Project objective

The objective of ShopSense AI is to demonstrate how LLMs, retrieval systems, tool calling, deterministic business logic and human approval can work together in a customer-support workflow.

The central design principle is:

**AI investigates and recommends. Python enforces policy. Humans approve higher-risk decisions. The database records the outcome.**