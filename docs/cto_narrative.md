# ShopSense AI: Customer Support Intelligence Platform

ShopSense AI is an AI-powered customer support intelligence platform designed for a fictional direct-to-consumer e-commerce business. Its objective is to streamline ticket handling by combining language-model capabilities with deterministic business rules, knowledge retrieval and human oversight.

The platform processes customer tickets through an integrated pipeline rather than treating classification, retrieval and action handling as independent components.

The first stage uses an LLM-based triage system to identify customer intent, urgency, sentiment and relevant entities such as order identifiers. Critical cases can be escalated before normal investigation proceeds.

For information-based queries, the system uses Retrieval-Augmented Generation (RAG). Customer-support knowledge is stored and indexed using ChromaDB, allowing relevant passages to be retrieved and supplied to the language model. Generated answers are checked against retrieved evidence and citations to reduce unsupported claims.

For order-related requests, an agent investigates using controlled tools for order lookup, knowledge search and policy checking. However, the language model does not have unrestricted authority to execute business actions. Proposed refunds, replacements and other actions are independently evaluated by deterministic Python business rules.

This separation is a central architectural decision: the AI investigates and recommends, while Python validates and controls execution. Rules prevent duplicate outcomes, enforce refund thresholds and identify requests requiring human approval.

Cases requiring intervention are recorded in SQLite and made available through a dedicated human-review CLI. Review decisions are validated against current information and business policies before being recorded. Database transactions, idempotency checks and integrity protections help prevent duplicate or inconsistent outcomes.

After processing, the pipeline reads the saved outcome from the database and generates a customer-facing reply draft. This ensures that replies reflect recorded decisions rather than unverified model recommendations. No real refunds, payments, courier operations or external customer messages are performed.

The implementation uses Python, OpenAI models, LangChain, ChromaDB, SQLite and Pydantic. Automated testing provides coverage across classification, retrieval, business rules, execution and human review. The current Stage 4.5 regression suite passes 3,926 tests.

The present implementation is intentionally local and uses demonstration data. It does not include production commerce integrations or automated customer communication. This approach prioritises explainability, controlled execution and human accountability while establishing a foundation that could later be extended with real service integrations and a production interface.
