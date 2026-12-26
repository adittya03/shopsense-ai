# Human review

Some tickets must not be decided automatically, such as refunds above ₹5,000 or a smoking power bank. The system then opens a **review**, and a person decides.

A "refund" here is only a row in the demo database. No money is paid, and nobody is contacted.

## Prewritten and live AI answers

| | Demo database | Normal database |
|---|---|---|
| Used with | `--demo` | no option |
| File | `storage/review-demo.db` | `DATABASE_PATH`, normally `storage/shopsense.db` |
| **AI answers** (triage, search, the agent's lookups and suggestion) | **PREWRITTEN** in `app/review_demo.py`. No model is called | **LIVE** answers from the OpenAI API |
| API key needed | No | Not for reviewing, only for the AI that decides tickets |
| Agent tools, policy checks, decision rules, reviews, human decisions, recording | Real application code | The same code |

Every command says at the top which of the two is used. The demo shows how the system **handles** AI answers. It does not show how good the AI is: a live model could answer differently.

Live tickets get into the normal database with `--execute`:

| Command | Effect |
|---|---|
| `python -m app.agent T-015` | Live AI decides. The result is only shown, and **nothing is written** |
| `python -m app.agent T-015 --execute` | Live AI decides, the result is **saved once**, and a reply is drafted. If a person is needed, a review is opened |

- Make a backup of the database before you use `--execute` for the first time. A saved result cannot be undone.
- It refuses to start if a protection of the database is missing, or if an older escalation has no review.
- If the AI does not answer, nothing is saved, and you can run the same command again.
- After a person has decided the review, the same command with `--execute` asks no AI and drafts the reply from the saved decision. No reply is ever sent.

### Questions that the AI cannot answer

A ticket can ask for something and also contain a general question, such as "Also, do you ship to Nepal?". Each independent question is answered separately from the help pages. If there is no reliable answer, a person must handle it:

| Ticket | What happens |
|---|---|
| Only general questions, no order ID, no reliable answer at all | An escalation is **saved**. Its review has no proposal, so there is nothing to approve |
| The same, but the ticket contains an order ID | The output shows `!!! OPEN FOR A PERSON`. Nothing is saved, because an escalation would hold up later refunds for that order |
| Some questions are answered and others are not | The reply repeats each answered question with its answer, and says that it does not answer everything. The output shows `!!! OPEN FOR A PERSON` |
| An action and an unanswered question | The action is saved as usual. The question does not block it, and the output shows `!!! OPEN FOR A PERSON` |

> **Limitation: open questions are not stored.** They are shown only in the output of the first run, so handle them immediately. If the action was saved, a second run asks no AI. It can only list the questions in the ticket under `CHECK`, without knowing which of them were open.

Other limits:

- Fixed rules find the questions, not an AI. A question without a question mark or a typical phrase can be missed. If triage says that the ticket contains something general but no question is found, a person is asked to read the whole ticket.
- Whether an answer covers only part of a question is recognised by typical phrases, such as "I cannot confirm". This list is not complete.
- At most three questions of a ticket are answered automatically. The others are shown as open.

## Commands

| Command | What it does |
|---|---|
| `python -m app.review_cli list` | Lists open reviews. Changes nothing |
| `python -m app.review_cli show 4` | Shows one review, open or closed. Changes nothing |
| `python -m app.review_cli decide 4` | Shows it, asks for a decision for every proposal, and saves after you type `yes` |
| `python -m app.review_cli prepare-demo` | Creates the demo database again. Earlier demo decisions are lost |
| `python -m app.review_cli prepare-demo --follow-up` | Keeps the demo database and adds one more ticket |

## A demonstration in seven steps

1. `python -m app.review_cli prepare-demo`
   T-001 is refunded automatically. T-010 and T-015 wait for a person.
2. `python -m app.review_cli --demo list`
3. `python -m app.review_cli --demo decide 4`
   Reject the refund of ₹6,097: type your name, `r`, `No photo` and `yes`.
4. `python -m app.review_cli prepare-demo --follow-up`
   The customer asks again, now only for the lamps. ₹3,598 is below the limit, but the system remembers the rejection and opens review 5.
5. `python -m app.review_cli --demo decide 5`
   Approve it: type your name, `a`, a reason, `4` as the earlier review, what is different now, and `yes`.
6. `python -m app.review_cli --demo show 5` shows the recorded action.
7. `python -m app.review_cli --demo show 4` shows that the rejection is still there.

## What protects a decision

- The reviewer cannot enter an amount. It comes from store policy, which is checked again when saving.
- If anything relevant changed after the review was shown, nothing is saved.
- Everything is saved together, or nothing. Closed reviews cannot be changed.
- An earlier decision against an item can only be reconsidered with its number and a reason.
- The AI agent has no access to these commands or to the code that saves decisions.

## Limits

- **There is no login.** The reviewer's name is a note, not proof of identity. A login is needed before this is used over a network.
- The review shows the customer's message, because the reviewer has to read it. Their email address is not shown.
- A saved decision cannot be undone.
