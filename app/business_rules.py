"""Fictional business rules for the ShopSense demo store.

THESE RULES ARE INVENTED FOR THIS PROJECT. They do not describe a real company
or legal requirements. This file is the single source of truth for the numbers:
the agent's policy checks read them from here, and a test confirms that the
knowledge-base documents state the same values. See docs/business_rules.md.

They are constants, not environment variables, because changing one also means
changing the published policy documents.
"""

# Money can be returned without human approval up to and including this total.
# It applies per order, adding earlier refunds, so splitting a claim into
# several smaller ones cannot avoid the limit.
REFUND_AUTO_APPROVE_LIMIT_INR = 5_000

# Days after delivery. The last day is included.
RETURN_WINDOW_DAYS = 10  # change of mind, unused items
DAMAGE_REPORT_WINDOW_DAYS = 7  # damaged, defective or wrong items

# An undelivered order qualifies for a refund or replacement once it is MORE
# than this many days past its expected delivery date.
DELAY_REMEDY_AFTER_DAYS = 7

ELECTRONICS_WARRANTY_MONTHS = 12
