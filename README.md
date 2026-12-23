# ShopSense AI

A customer support intelligence platform for a **fictional** D2C e-commerce store. It reads a support ticket, finds the relevant policy, decides what to do within fixed business rules, and drafts the reply.

> **Status: Stages 1 and 2 of 7 are built.** Retrieval, the agent, the API and the UI are not built yet.

## Progress

| Assignment component | Stage | Status |
|---|---|---|
| Foundation: configuration, schemas, database, demo data | 1 | Done |
| 1. Ticket triage and classification | 2 | Built; run `python -m evals.triage` for live accuracy |
| 2. RAG knowledge retrieval | 3 | To do |
| 3. Agentic decision and action layer | 4 | To do |
| Integration: one pipeline and API | 5 | To do |
| Streamlit console | 6 | To do |
| Evaluation report | 7 | Triage done, other components to do |
| 4. Architecture diagram and CTO narrative | 7 | To do |

## Setup

You need Python 3.12 or 3.13. Some ChromaDB dependencies are not available for Python 3.14 on every Mac yet.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and set `OPENAI_API_KEY`. Git ignores this file. You can create the database and run the tests without a key.

```bash
python -m app.database --reset   # create the demo database
python -m pytest                 # offline tests, no API cost
python -m scripts.check_openai   # check the models on your account (uses the API)
```

## Choosing models

Models are set in `.env`, so changing one needs no code change. `OPENAI_CHAT_MODEL` applies to every component, and `TRIAGE_MODEL`, `ANSWER_MODEL` or `AGENT_MODEL` overrides it for one.

A chat model must support **structured outputs and function calling**. These were checked against OpenAI's documentation on 23 December 2026:

| Model | Input / output per 1M tokens | Use |
|---|---|---|
| [`gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) | $0.10 / $0.50 | Default |
| [`gpt-6.1-terra`](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | $1.00 / $5.00 | Stronger option, for example for the agent |
| [`text-embedding-3-small`](https://developers.openai.com/api/docs/models/text-embedding-3-small) | $0.02 / – | Embeddings |

`scripts.check_openai` makes real calls to confirm that your account can use the configured models. Run it after any model change.

## Ticket triage

`app/triage` makes one structured call per ticket and returns the intent, urgency, sentiment, entities and a short summary.

```bash
python -m app.triage T-001                            # a sample ticket
python -m app.triage --text "Where is order SS-1058?" # your own text
python -m evals.triage                                # live accuracy on 45 tickets
```

- **Labels** can only be values from fixed lists. The definitions in `app/schemas.py` are used both to label the test tickets and to instruct the model.
- **Order IDs are checked in code.** An ID must appear in the ticket, so the model cannot invent one. A pattern match also finds any ID the model misses.
- **Failures are never turned into a guess.** The classifier raises a configuration, availability or output error, and the pipeline (Stage 5) will send that ticket to a person.
- **Privacy:** the customer's email address is not sent to the model, and requests ask OpenAI not to store the response.

## Business rules

Refunds of up to **₹5,000 per order** can be made automatically. Anything higher goes to a person. This and the other rules are **invented for the demo** and are listed in [docs/business_rules.md](docs/business_rules.md).

## Demo data

| File | Contents |
|---|---|
| `data/orders.json` | 20 orders covering each policy path and its limits |
| `data/prior_actions.json` | An earlier refund, used to test duplicate requests |
| `data/sample_tickets.json` | 30 tickets with expected results |
| `data/triage_edge_cases.json` | 15 difficult triage cases, such as sarcasm, Hindi and misleading words |
| `data/knowledge_base/` | 10 documents: 9 public, 1 internal |
| `data/knowledge_questions.json` | 16 retrieval questions, 3 with no answer in the documents |

The tickets cover refunds, damaged and wrong items, delays, cancellations, order status, payments, general questions, safety reports, prompt injection and requests about someone else's order.

## How quality will be measured

| Question | Measure | Answer key |
|---|---|---|
| Is the ticket classified correctly? | Accuracy per field, F1 per intent | `primary_intent`, `urgency`, `sentiment`, `order_ids` |
| Is the right document found? | Hit rate and mean reciprocal rank | `source_doc_ids`, `expected_doc_ids` |
| Does it say when it doesn't know? | Refusal rate on unanswerable questions | Questions with no expected document |
| Is the decision right? | Match on decision, actions and amount | `decision`, `action_types`, `amount_inr` |
| Is the reply correct? | Required and forbidden statements | `reply_must_convey`, `reply_must_not_convey` |

## Security note

ChromaDB 1.5.9 is affected by CVE-2026-45829, which had no fixed release on 23 December 2026. The flaw is in Chroma's Python HTTP server. This project uses Chroma embedded in the application and must not run that server.
