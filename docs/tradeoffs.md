# Engineering Trade-offs

While building ShopSense AI, I had to make a few decisions about which technologies to use and how much functionality to implement. Since this was a local project with a limited timeline, I focused on getting the complete workflow working rather than introducing technologies that weren't really needed.

## 1. SQLite instead of PostgreSQL

I chose SQLite because the project runs locally and uses sample customer and order data. It was sufficient for storing tickets, orders, actions and human-review records without requiring a separate database server.

I also used SQLite transactions and database triggers to protect important operations.

For a production system with multiple users and concurrent requests, I would consider PostgreSQL.

## 2. ChromaDB for vector storage

I used ChromaDB to store and retrieve knowledge-base documents. It was relatively straightforward to set up locally and worked well for experimenting with semantic search.

A managed vector database might make more sense if the application eventually needs to handle a much larger knowledge base or production traffic. I didn't think that complexity was necessary for this assignment.

## 3. RAG instead of relying only on the LLM

I didn't want the model answering company-policy questions entirely from its general training knowledge.

Using RAG allows the system to retrieve relevant passages from the company's knowledge base before generating an answer. I also added citation and evidence checks to reject answers that don't meet the application's validation requirements.

This doesn't guarantee that every answer is correct, but it gives the system a better basis for responding.

## 4. Python business rules instead of trusting the agent

This was one of the most important decisions in the project.

I didn't want the LLM deciding independently whether a refund should be approved. The model can investigate and suggest an action, but Python checks the actual business rules before anything is saved.

This makes decisions easier to test and prevents the model from bypassing important restrictions.

## 5. Human review instead of automatic approval

Some requests should not be handled automatically. For example, a refund above the configured ₹5,000 threshold requires human approval.

I implemented a separate review CLI so a person can inspect the proposal and record a decision. The system checks the current information and business rules again before accepting that decision.

A web-based review interface could be added later, but a CLI was sufficient to demonstrate the workflow.

## 6. CLI instead of a frontend

I considered keeping the project focused on the backend rather than spending time building a user interface.

The CLI makes it possible to demonstrate ticket processing, database execution and human review without introducing another layer of complexity.

A frontend would be a useful next step, but it wasn't essential to demonstrate the assignment requirements.

## 7. Local execution instead of real integrations

I used sample tickets, local order data and a local database. I deliberately avoided connecting to real payment, courier or e-commerce services.

This allowed me to demonstrate the decision-making and approval process without performing actual customer or financial operations.

**Overall, I chose the simplest approach that allowed me to demonstrate the complete workflow while keeping important business decisions under programmatic and human control.**
