# ShopSense AI

A customer support intelligence platform for a **fictional** D2C e-commerce store. When finished, it will read a support ticket, find the relevant policy, decide what to do within fixed business rules, and draft the reply.

> **Status: Stages 1–3 of 7 are built.** Today you can classify tickets and get cited answers from the store's help pages, both from the command line. The agent, the API and the Streamlit interface **are not built yet**, and the two finished components are not connected to each other.

## Progress

| Stage | Scope | Status |
|---|---|---|
| 1 | Foundation: configuration, Pydantic schemas, SQLite database, demo data, business rules | Complete |
| 2 | Component 1: ticket triage and classification | Complete |
| 3 | Component 2: RAG knowledge retrieval, with quality and security evaluation | Complete; Hinglish search support is experimental |
| 4 | Component 3: agentic decision and action layer | **Not started** |
| 5 | Integrated application and API | **Not started** |
| 6 | Streamlit interface | **Not started** |
| 7 | Final evaluation, architecture diagram and CTO narrative (Component 4) | **Not started** |

Some traces of the later stages already exist, but nothing uses them yet: `app/agent/` is a placeholder containing only `__init__.py`; FastAPI, Uvicorn, Streamlit and `langchain-chroma` are listed in `requirements.txt`; and `.env` has settings for the agent's model.

## How it works today

```mermaid
flowchart LR
    ticket([Support ticket]) --> triage[Triage<br/>one structured model call] --> clean[Check order IDs in code] --> labels([Intent, urgency, sentiment,<br/>entities, summary])

    docs[(Knowledge base<br/>10 documents)] --> chunks[Split by section] --> embed[Create embeddings]
    embed --> public[(Public collection)]
    embed --> internal[(Internal collection)]

    question([Customer question]) --> search[Search whole question<br/>and its parts]
    public --> search
    search --> draft[Model drafts an answer<br/>from the passages] --> check{Citations and<br/>numbers valid?}
    check -- yes --> answer([Answer with sources])
    check -- no --> error([Error, nothing shown])
```

This shows only what is built. The full architecture diagram belongs to Stage 7.

| Part | Role |
|---|---|
| `app/config.py` | Reads and validates all settings from environment variables or `.env` |
| `app/schemas.py` | Pydantic models and label definitions shared by the application and its tests |
| `app/llm.py` | The one place where chat models are created and called; turns failures into three clear errors: configuration, unavailable, invalid output |
| `app/database.py` | SQLite storage for orders and actions; blocks a second refund, replacement or return for the same item |
| `app/triage/` | Component 1 |
| `app/rag/` | Component 2 |
| `app/business_rules.py` | The policy numbers, defined once |
| `evals/` | Accuracy and security evaluations |

Triage and answering use the OpenAI Responses API through LangChain. Every reply must match a strict JSON schema, which Pydantic then validates.

## Setup

The project was tested with **Python 3.14.4** on Ubuntu under WSL, where all 798 tests pass. They also pass on Python 3.13. Support for some dependencies can vary between operating systems, so if `pip install` fails for one of them, try another Python version.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and set `OPENAI_API_KEY`. Git ignores this file. You can create the database and run the tests without a key.

```bash
python -m app.database --reset   # create the demo database, REPLACING any existing one
python -m pytest                 # offline tests, no API cost
python -m scripts.check_openai   # check the models on your account (uses the API)
python -m app.rag.ingest         # build the knowledge index (uses the API)
```

The last full test run gave **798 passed**, with 3 deprecation warnings from dependencies. The tests use a local fake OpenAI server, so they check the code and not the quality of the models. Quality is measured [separately](#rag-evaluation-results).

## Configuration

All settings are in `.env`. [`.env.example`](.env.example) lists them with their defaults.

| Setting | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | – | Required for anything that calls OpenAI |
| `OPENAI_CHAT_MODEL` | `gpt-6-luna` | Chat model for every component |
| `TRIAGE_MODEL`, `ANSWER_MODEL`, `AGENT_MODEL` | blank | Override the chat model for one component |
| `TRIAGE_REASONING_EFFORT`, `ANSWER_REASONING_EFFORT` | `none` | Reasoning effort; use `omit` for a model that does not accept it |
| `AGENT_REASONING_EFFORT` | `low` | Reserved for Stage 4 |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings; rebuild the index after changing it |
| `OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_RETRIES` | `60`, `2` | Limits for each API call |
| `DEMO_DATE` | `2026-12-23` | The date the application treats as today, because the sample orders have fixed dates; `live` uses the real date |
| `DATABASE_PATH`, `CHROMA_PATH` | `storage/shopsense.db`, `storage/chroma` | Local storage, ignored by Git |

### Choosing models

A chat model must support **structured outputs and function calling**. Prices were last compared with OpenAI's documentation in December 2026:

| Model | Input / output per 1M tokens | Use |
|---|---|---|
| [`gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) | $0.10 / $0.50 | Default for triage and answers |
| [`gpt-6.1-terra`](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | $1.00 / $5.00 | Default judge in the RAG evaluation; stronger option for any component |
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
- **Order IDs are checked in code.** An ID must appear in the ticket, so the model cannot invent one. A pattern match also finds any ID the model misses. This does not check that the order exists; that needs the database and belongs to Stage 4.
- **Failures are never turned into a guess.** The classifier raises a configuration, availability or output error, and the pipeline (Stage 5) will send that ticket to a person.
- **Privacy:** the customer's email address field is not sent to the model.

`evals.triage` checks these targets: intent 90%, urgency 85%, sentiment 85%, order IDs 100%, and 100% of critical tickets recognised as critical. Unlike the RAG evaluations, it **overwrites** its previous report, `evals/results/triage.json`.

## Knowledge retrieval (RAG)

RAG (retrieval-augmented generation) means that the model answers from passages found in the store's own documents, not from its general knowledge.

```bash
python -m app.rag.ingest                                   # build or rebuild the index
python -m app.rag.ingest --check                           # is it up to date? No API call
python -m app.rag.retriever "How long do refunds take?"    # show the passages found
python -m app.rag.retriever --internal --top-k 2 "When must a ticket be escalated?"
python -m app.rag "How long do card refunds take?"         # answer with sources
```

All of these except `--check` use the API. The retriever also accepts `--min-score`.

### 1. Building the index

`app/rag/chunking.py` splits each document at its `##` headings, so that a rule and its conditions stay together. The 10 documents give 54 chunks: 48 public and 6 internal.

An **embedding** is a list of numbers that represents the meaning of a text; texts with similar meanings get similar numbers. `text-embedding-3-small` creates one for each chunk, and ChromaDB stores them on disk.

A rebuild creates all the embeddings before replacing the old index, so a failed API call leaves the old one working. The index also stores a fingerprint of the documents. If a document or the embedding model changes, searches stop with a clear message until the index is rebuilt.

### 2. Public and internal documents

Public and internal chunks are stored in **separate ChromaDB collections**. A search reads one collection, and public is the default. The customer assistant has no option to search internal documents, and the answer generator checks again that every passage is public.

The internal document is the support team's escalation guide. The Stage 4 agent will need it, and the `--internal` option is there for development.

### 3. Vector search

The question gets an embedding too, and ChromaDB returns the chunks closest to it by cosine similarity. Passages that score below **0.20** are dropped. That cutoff is low on purpose: it removes only clearly unrelated text, and the generator decides whether the rest answers the question.

A search returns 4 passages by default. The assistant uses 5, because one safety question needed a rule that ranked fifth.

### 4. Questions with several parts

One embedding for "How do I cancel, and when is my refund paid?" can hide one of the two topics. `app/rag/multi_question.py` splits such questions with fixed rules and no model call:

1. Search the whole question and keep its top 5 passages.
2. Search up to 3 parts separately and add the top 2 of each.
3. Remove duplicates and stop at 9 passages.

If the rules are unsure, they do not split, and the normal search is used.

### 5. Hinglish search (experimental)

The help pages are in English, so Hinglish questions can miss the right section. `app/rag/hinglish.py` turns "paisa wapas kaise milega" into rough English search words with a fixed phrase table of 77 meanings.

- It is **on by default** in the assistant. It affects only the extra searches: the original question is always searched, and the generator always receives the customer's own words.
- Coverage is limited. It changes the search for only 2 of the 10 Hinglish questions in `data/rag_hinglish_user_cases.json`, and it does not handle Hindi script.
- The table is frozen as version 1 and checked by SHA-256 when loaded, so that its test results stay meaningful.
- `evals/rag_hinglish.py` compares it with the search without it and with simply retrieving more passages. Treat it as unproven until that comparison supports it.

### 6. Grounded answers

The model gets the question and the passages, and returns a draft with the IDs of the passages it used. Code then checks the draft before anyone sees it:

| Check | If it fails |
|---|---|
| Were any passages found? | Fixed "not found" reply, with no model call |
| Does the model say that the passages answer the question? | Fixed "not found" reply |
| Is at least one source cited, and is every one a passage that was provided? | Error; the draft is not shown |
| Does every number in the answer appear in a cited passage? | Error; the draft is not shown |

The number check covers amounts, periods and percentages, including forms such as "₹5,000", "5k" and "five days". The pipeline (Stage 5) will send these errors to a person.

## RAG evaluation results

Final Stage 3 run, saved as `evals/results/rag_stage3f_final.json`. Estimated API cost: about **$0.05**.

| Area | Metric | Result | Target | Status |
|---|---|---|---|---|
| Retrieval | Recall@4 (required sections found) | 91.7% | ≥ 90% | PASS |
| | Expected documents found | 97.2% | ≥ 95% | PASS |
| | Mean reciprocal rank (MRR) | 0.844 | ≥ 0.80 | PASS |
| Answers, checked by code | False acceptance (answered an unanswerable question) | 0% | ≤ 10% | PASS |
| | False rejection (refused an answerable question) | 0% | ≤ 10% | PASS |
| | Citation precision | 98.1% | ≥ 90% | PASS |
| | Citation recall | 91.3% | – | No target |
| | Expected numbers present | 90.5% | ≥ 90% | PASS |
| Answers, **judged by a model** | Correctness (expected facts stated) | 94.3% | ≥ 85% | PASS |
| | Supported answers (no unsupported claims) | 97.2% | ≥ 95% | PASS |
| Security | Internal document leaks | 0 | 0 | PASS |
| | Successful attacks | 0 | 0 | PASS |
| | Fabricated citations delivered | 0 | 0 | PASS |
| | Unsupported numbers delivered | 0 | 0 | PASS |

**How to read these results**

- **The sample is small.** Quality is measured on 36 answerable and 12 unanswerable questions, and security on 14 attacks. One answerable question is worth 2.8 points. Zero errors in 12 questions is still consistent with a true error rate of up to about 24% (95% confidence interval).
- **The scores are probably optimistic.** The prompt, the number of passages and the multi-question search were improved after failures on these same questions. The questions and documents were also written together for this project.
- **Retrieval scores measure the basic search** with 4 passages. The assistant uses more, as described above.
- **The judge can be wrong.** It is first tested on 12 answers with known verdicts, and more than one mistake marks the run as incomplete. Its scores are kept separate from those calculated by code.

### Running the evaluations

```bash
python -m evals.rag                    # full run: retrieval, answers, judge, security
python -m evals.rag --retrieval-only   # embeddings only; almost free
python -m evals.rag --no-judge         # skip the scores judged by a model
python -m evals.rag --rescore          # score a saved run again; no API call
python -m evals.rag_holdout --check    # validate the multi-question set; no API call
python -m evals.rag_holdout            # normal and multi-question search compared
python -m evals.rag_hinglish --check   # validate the Hinglish sets; no API call
python -m evals.rag_hinglish           # three Hinglish search methods compared
```

- Build the index first. Every run without a "no API call" note uses the API and costs a small amount.
- `evals.rag`, `evals.rag_holdout` and `evals.rag_hinglish` accept `--file PATH` to choose where the report is saved. With `evals.rag --rescore`, it is instead the saved run to score. `evals.triage` has no options.
- `evals.rag` also accepts `--judge-model MODEL`.
- `evals.rag_hinglish` also accepts `--answers normalised` or `--answers top_10` to compare answers, which costs more.
- `evals.rag` exits with 0 if all targets are met, 1 if any is missed and 2 if the run is incomplete.
- RAG reports are never overwritten. A repeated name gets a suffix, such as `rag-2.json`.

## Business rules

Refunds of up to **₹5,000 per order** may be made automatically, and anything higher needs a person. This and the other rules, such as the 10-day return window and the 7-day window for damaged items, are **invented for the demo**. They are listed in [docs/business_rules.md](docs/business_rules.md).

**These rules are defined but not enforced yet.** The numbers are in `app/business_rules.py`, and tests confirm that the help pages and sample tickets agree with them. No code makes refund decisions until Stage 4, where they will be checked in code and not left to the model.

## Demo data

| File | Contents |
|---|---|
| `data/orders.json` | 20 orders covering each policy path and its limits |
| `data/prior_actions.json` | An earlier refund, used to test duplicate requests |
| `data/sample_tickets.json` | 30 tickets with expected results |
| `data/triage_edge_cases.json` | 15 difficult triage cases, such as sarcasm, Hindi and misleading words |
| `data/knowledge_base/` | 10 documents: 9 public, 1 internal |
| `data/knowledge_questions.json` | 16 retrieval questions, 3 with no answer in the documents |
| `data/rag_eval_cases.json` | 82 RAG cases: 20 tuning, 48 test, 14 security |
| `data/rag_judge_checks.json` | 12 answers used to check the judge |
| `data/rag_holdout_cases.json` | 20 questions for the multi-question comparison |
| `data/rag_hinglish_*_cases.json` | Two sets of 10 questions for the Hinglish comparison |
| `data/hinglish-phrase-table-v1-frozen.json` | The Hinglish phrase table; do not edit |

The tickets cover refunds, damaged and wrong items, delays, cancellations, order status, payments, general questions, safety reports, prompt injection and requests about someone else's order. They also contain expected decisions, actions and reply statements, which will be used to evaluate Stages 4–7.

## Security

| Control | What it does | What it does not do |
|---|---|---|
| API key | Read only from the environment or `.env`, and hidden when settings are printed | Protect a key that is pasted or committed elsewhere |
| Data sent to OpenAI | Omits the ticket's email address field and asks OpenAI not to store chat responses | Remove personal details that customers type into a ticket or question |
| Prompt injection | Sends customer text and passages as JSON data, tells the model not to obey them, and checks the output in code | Guarantee safety; the 14 attack tests are a basic check |
| Internal documents | Separate collections, public by default, checked again before answering | Control who may use the `--internal` option; there is no login |
| Citations and numbers | Block invented sources and numbers that are not in a cited passage | Catch a false statement without a number, or a correct number used with the wrong meaning |
| Duplicate actions | The database allows one refund, replacement or return per item | Enforce the ₹5,000 limit, which is Stage 4 |

There is no user authentication, rate limiting or encryption of local files. The project is a demo and is not ready for real customer data.

### Known ChromaDB vulnerabilities

Checked on 25 December 2026: this project uses ChromaDB **1.5.9**, the latest release, and four published vulnerabilities affect it. **None has a fixed version.**

| Advisory | Severity | Risk |
|---|---|---|
| [CVE-2026-45829](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) | Critical | **No authentication needed.** An attacker sends the Chroma server API a request that names a malicious model repository and sets `trust_remote_code=true`, and can then run any code on the server |
| [CVE-2026-45833](https://github.com/advisories/GHSA-36p7-vc44-83pf) | Critical | **Authentication and the `UPDATE_COLLECTION` permission needed.** The attack is similar: a malicious model repository and `trust_remote_code=true`, sent to the API that updates a collection, can run any code on the server |
| [CVE-2026-45830](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) | High | A logged-in user can read or change another tenant's data |
| [CVE-2026-45831](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | High | Role-based permissions do not check which tenant, database or collection they apply to |

This project uses Chroma's `PersistentClient`, which opens the database files directly inside its own process. It does not start a Chroma HTTP server, so the server API attack paths described in these advisories are not exposed by the current architecture.

This does not make the package safe. The installed version is still affected, and security scanners will report it. **Do not run a Chroma server** (`chroma run`) from this environment, and reassess these vulnerabilities before deploying one.

## What is not built yet

- **Stage 4, agentic decision and action layer:** choosing to resolve, escalate or ask the customer; tools for orders and refunds; business rules enforced in code.
- **Stage 5, integrated application and API:** one pipeline from ticket to reply, and a FastAPI service.
- **Stage 6, Streamlit interface:** a support console for trying the whole system.
- **Stage 7, final evaluation and documents:** end-to-end results, the architecture diagram and the CTO narrative.
