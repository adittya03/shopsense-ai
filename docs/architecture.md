# ShopSense AI — System Architecture

## 1. Overview

ShopSense AI is an integrated customer support intelligence platform for a fictional direct-to-consumer e-commerce business.

It processes customer support tickets through a pipeline combining AI-powered classification, knowledge retrieval, order investigation, business-policy validation, controlled action execution, human review and customer reply drafting.

The system follows a central design principle:

**AI investigates and recommends; deterministic Python business rules control decisions and execution.**

No real refunds, replacements, payments or customer communications are performed. Actions are recorded only in the local demonstration database.

## 2. High-Level Architecture

```mermaid
flowchart TD
    A[Customer Support Ticket] --> B[CLI Entry Point]
    B --> C[Ticket Pipeline]

    C --> D[Preflight and Database Protection]
    D --> E[Ticket Workflow]

    E --> F[Ticket Triage]
    F --> G{Urgency and Safety Checks}

    G -->|Critical| K[Escalation Decision]
    G -->|Normal| H[Knowledge Retrieval - RAG]

    H --> I[Agent Investigation]
    I --> J[Order Lookup and Policy Tools]
    J --> L[Python Decision and Policy Validation]

    L --> M{Decision Outcome}

    M -->|Permitted| N[Controlled Executor]
    M -->|Needs Approval| O[Escalation and Review Record]
    M -->|Prohibited or No Action| P[Recorded or Returned Decision]

    N --> Q[SQLite Database]
    O --> Q
    P --> Q
    K --> Q

    Q --> R[Database Read-back]
    R --> S[Customer Reply Draft]

    O --> T[Human Review CLI]
    T --> U[Human Decision Engine]
    U --> Q
```

## 3. Main Components

### 3.1 Ticket Pipeline

Entry point: `app/pipeline.py`

Coordinates the complete ticket-processing lifecycle:

1. Checks system readiness and database protections.
2. Invokes the ticket decision workflow.
3. Processes general customer questions using retrieved evidence.
4. Saves permitted actions or escalations.
5. Reads the saved outcome from the database.
6. Generates a customer-facing reply draft.

If a ticket already has a saved business outcome, the pipeline reuses that result rather than repeating the AI decision and creating duplicate actions.

### 3.2 Ticket Triage

Location: `app/triage/`

Classifies incoming tickets using the LLM layer.

Extracts:
- Primary and secondary intent.
- Urgency.
- Customer sentiment.
- Relevant entities, including order identifiers.

Critical-urgency tickets can be escalated before normal retrieval and investigation.

### 3.3 Knowledge Retrieval (RAG)

Location: `app/rag/`

Uses a knowledge base and ChromaDB to retrieve relevant customer-support information.

The retrieval and generation stages are separate.

The system retrieves relevant passages and provides them to the answer generator. Generated answers are checked against retrieved evidence and citations before being accepted.

The public knowledge base is used for customer-facing answers.

### 3.4 Agent Investigation

Location: `app/agent/`

The support agent investigates customer requests using controlled tools:

- `lookup_order`: retrieves relevant order information.
- `search_knowledge`: searches the knowledge base.
- `check_policy`: evaluates proposed actions against business rules.

The agent does not have direct access to the human decision-writing mechanism or unrestricted database writes.

### 3.5 Deterministic Policy and Decision Layer

Location: `app/agent/policy_rules.py`, `app/agent/decisions.py`, `app/business_rules.py`

Python validates proposed actions independently of the LLM.

It checks eligibility, order status, previous outcomes, refund limits and approval requirements.

Examples include:
- Preventing duplicate refunds.
- Requiring human approval above the configured ₹5,000 threshold.
- Preventing prohibited actions.
- Checking combined proposed amounts.

The model cannot override these rules.

### 3.6 Controlled Execution and Persistence

Location: `app/agent/executor.py`, `app/database.py`

The executor performs controlled writes to the local SQLite database.

It rechecks policy before saving, uses database transactions and protects against duplicate execution and concurrency issues.

A saved action is a demonstration record, not a real-world financial or logistics operation.

### 3.7 Human Review

Location: `app/review_cli.py`, `app/review_decision.py`

Cases requiring human approval are recorded for review.

The reviewer can inspect proposals and submit decisions with reasons.

The decision engine:
- Validates the review against current information.
- Checks for stale proposals.
- Rechecks business policies.
- Prevents conflicting or duplicate decisions.
- Records the resulting decision atomically.

The human review process is separate from the AI investigation process.

### 3.8 Reply Generation

Location: `app/agent/replies.py`

Generates a customer-facing reply draft using saved database outcomes and grounded knowledge-base answers.

It distinguishes between:
- Completed actions.
- Prohibited requests.
- Pending human review.
- Manually referred cases.
- General questions.

The reply is not automatically sent to customers.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and orchestration |
| OpenAI API | LLM-powered classification and reasoning |
| LangChain | LLM integration and structured model interactions |
| ChromaDB | Vector storage and semantic retrieval |
| SQLite | Orders, tickets, actions and review records |
| Pydantic | Structured data validation |
| Pytest | Automated testing |

## 5. Safety and Reliability Principles

1. The LLM proposes; Python validates.
2. AI investigation tools do not perform business actions.
3. Business rules are checked again before execution.
4. Human approval is required where policy demands it.
5. Stale review decisions are rejected.
6. Database operations use transaction and integrity protections.
7. Duplicate actions are prevented.
8. Replies are based on saved outcomes rather than unverified AI claims.
9. No real payments, refunds, courier operations or external customer communications are performed.

## 6. Execution Modes

Read-only decision:

```bash
python -m app.agent T-001
```

This runs the investigation and displays the proposed decision without saving an outcome.

Integrated execution:

```bash
python -m app.agent T-015 --execute
```

This runs the integrated pipeline and may save a permitted action or escalation in the local database. It does not perform a real-world action.

Human review:

```bash
python -m app.review_cli list
python -m app.review_cli show 3
```

The reviewer can inspect and decide pending cases through the interactive review CLI.

## 7. Current Scope and Limitations

- The application uses sample customer tickets and demonstration order data.
- The order lookup is local rather than connected to a live commerce platform.
- Customer replies are drafts and are not sent externally.
- Human review is performed through a local CLI.
- The system has no production payment, refund or courier integrations.
- The sample dataset is intended for demonstration and evaluation.

The architecture is designed to demonstrate an end-to-end customer support workflow while keeping business execution controlled, auditable and subject to human oversight.
