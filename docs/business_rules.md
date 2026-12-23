# Business rules (fictional)

**These rules are invented for this demo.** ShopSense is not a real company, and the rules do not describe any real store's policy or legal obligations.

The numbers live in [`app/business_rules.py`](../app/business_rules.py). Automated tests confirm that the knowledge-base documents state the same values.

## Automatic refund limit: ₹5,000

| Rule | Detail |
|---|---|
| Limit | Up to and including ₹5,000 can be returned automatically. |
| Above the limit | A person must approve it. The system escalates and does not promise a refund. |
| Counted per order | Earlier refunds on the same order are included, so splitting a claim does not avoid the limit. |
| Prepaid cancellations | The same limit applies, because money is returned. |
| Cash on delivery cancellations | No money was taken, so the limit does not apply. |

**Why have a limit?** It caps the loss from any single wrong automated decision. ₹5,000 is an arbitrary demo value. A real store would choose it from its order values, refund-abuse rate and review costs.

## Other rules

| Rule | Value |
|---|---|
| Change-of-mind return window | 10 days after delivery |
| Damaged, defective or wrong item | Report within 7 days of delivery |
| Late delivery | Refund or replacement once more than 7 days past the expected date |
| Cancellation | Only before dispatch, and only for the whole order |
| Electronics warranty | 12 months; every claim goes to a specialist |
| Outcome per item | One refund, replacement or return pickup |
| Safety reports | Always go to a person |
| Order details | Shared only with the email address on the order |

## Demo date

The sample orders have fixed dates, so the application treats **23 December 2026** as today (`DEMO_DATE` in `.env`). This gives the same decisions whenever the demo is run.
