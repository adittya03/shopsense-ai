"""SQLite storage for the mock orders and the actions taken on them.

Create or reset the demo database:

    python -m app.database --reset

Add what reviews and approvals need to an existing database, keeping all its data:

    python -m app.database --upgrade
"""

import argparse
import json
import sqlite3
import sys
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.sample_data import load_orders, load_prior_actions
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    NewAction,
    NewReview,
    Order,
    OrderItem,
    OrderStatus,
    ProposalDecision,
    ProtectedOrder,
    ReviewAction,
    ReviewClosing,
    ReviewRecord,
    normalize_order_id,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    customer_name     TEXT NOT NULL,
    customer_email    TEXT NOT NULL,
    status            TEXT NOT NULL,
    payment_method    TEXT NOT NULL,
    order_date        TEXT NOT NULL,
    expected_delivery TEXT NOT NULL,
    shipped_date      TEXT,
    delivered_date    TEXT,
    tracking_number   TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id       TEXT NOT NULL REFERENCES orders(order_id),
    sku            TEXT NOT NULL,
    name           TEXT NOT NULL,
    category       TEXT NOT NULL,
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_inr INTEGER NOT NULL CHECK (unit_price_inr > 0),
    returnable     INTEGER NOT NULL,
    PRIMARY KEY (order_id, sku)
);

CREATE TABLE IF NOT EXISTS actions (
    action_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id   TEXT NOT NULL,
    action_type TEXT NOT NULL,
    order_id    TEXT REFERENCES orders(order_id),
    sku         TEXT,
    amount_inr  INTEGER NOT NULL CHECK (amount_inr >= 0),
    reason      TEXT NOT NULL,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (order_id, sku) REFERENCES order_items(order_id, sku)
);

-- Each item can have one outcome: a refund, a replacement or a return pickup.
-- The database enforces this, so a repeated request cannot pay out twice.
CREATE UNIQUE INDEX IF NOT EXISTS one_remedy_per_item
    ON actions(order_id, sku)
    WHERE action_type IN ('refund', 'replacement', 'return_pickup');
"""

# Added after the tables above, so an existing database gets these from Database.upgrade().
# A CHECK can only look at its own row. The triggers look at other rows as well. Foreign keys
# are enforced only because Database._connect switches them on.
REVIEW_SCHEMA = (
    """
CREATE TABLE reviews (
    review_id           INTEGER PRIMARY KEY REFERENCES actions(action_id),
    ticket_id           TEXT NOT NULL UNIQUE,
    opened_because      TEXT NOT NULL CHECK (trim(opened_because) <> ''),
    evidence_problems   TEXT NOT NULL CHECK (json_type(evidence_problems) = 'array'),
    unmatched_order_ids TEXT NOT NULL CHECK (json_type(unmatched_order_ids) = 'array'),
    customer_email      TEXT,
    ticket_text         TEXT,
    reviewer_name       TEXT CHECK (trim(reviewer_name) <> ''),
    closed_at           TEXT,
    fingerprint         TEXT CHECK (trim(fingerprint) <> ''),
    outcome             TEXT CHECK (outcome IN ('referred', 'no_remedy', 'settled_outside')),
    reason              TEXT CHECK (trim(reason) <> ''),
    CONSTRAINT closed_review_names_its_reviewer
        CHECK ((closed_at IS NULL) = (reviewer_name IS NULL)),
    CONSTRAINT closed_review_has_a_fingerprint
        CHECK ((closed_at IS NULL) = (fingerprint IS NULL)),
    CONSTRAINT personal_data_only_while_open
        CHECK ((closed_at IS NULL) = (customer_email IS NOT NULL)
           AND (closed_at IS NULL) = (ticket_text IS NOT NULL)),
    CONSTRAINT outcome_only_with_a_reason_and_when_closed
        CHECK ((outcome IS NULL) = (reason IS NULL)
           AND (outcome IS NULL OR closed_at IS NOT NULL))
)""",
    """
CREATE TABLE review_orders (
    review_id INTEGER NOT NULL REFERENCES reviews(review_id),
    order_id  TEXT NOT NULL REFERENCES orders(order_id),
    reason    TEXT NOT NULL
        CHECK (reason IN ('action_needs_approval', 'whole_ticket', 'order_unclear')),
    PRIMARY KEY (review_id, order_id)
)""",
    """
CREATE TABLE review_actions (
    review_id              INTEGER NOT NULL REFERENCES reviews(review_id),
    position               INTEGER NOT NULL
        CHECK (typeof(position) = 'integer' AND position > 0),
    order_id               TEXT REFERENCES orders(order_id),
    affected_skus          TEXT NOT NULL CHECK (json_type(affected_skus) = 'array'),
    proposal               TEXT NOT NULL CHECK (json_type(proposal) = 'object'),
    decision               TEXT NOT NULL DEFAULT 'pending'
        CHECK (decision IN ('pending', 'approved', 'rejected', 'handled_manually')),
    outcome                TEXT CHECK (outcome IN ('referred', 'no_remedy', 'settled_outside')),
    reason                 TEXT CHECK (trim(reason) <> ''),
    reconsiders_review_id  INTEGER REFERENCES reviews(review_id),
    reconsideration_reason TEXT CHECK (trim(reconsideration_reason) <> ''),
    approved_amount_inr    INTEGER NOT NULL DEFAULT 0
        CHECK (typeof(approved_amount_inr) = 'integer' AND approved_amount_inr >= 0),
    recorded_action_ids    TEXT NOT NULL DEFAULT '[]'
        CHECK (json_type(recorded_action_ids) = 'array'),
    PRIMARY KEY (review_id, position),
    CONSTRAINT items_belong_to_an_order
        CHECK (order_id IS NOT NULL OR json_array_length(affected_skus) = 0),
    CONSTRAINT every_decision_has_a_reason
        CHECK ((decision = 'pending') = (reason IS NULL)),
    CONSTRAINT outcome_exactly_when_handled_manually
        CHECK ((decision = 'handled_manually') = (outcome IS NOT NULL)),
    CONSTRAINT recorded_exactly_when_approved
        CHECK ((decision = 'approved') = (json_array_length(recorded_action_ids) > 0)),
    CONSTRAINT amount_only_when_approved
        CHECK (decision = 'approved' OR approved_amount_inr = 0),
    CONSTRAINT reconsidering_needs_a_reason
        CHECK ((reconsiders_review_id IS NULL) = (reconsideration_reason IS NULL)
           AND (reconsiders_review_id IS NULL
                OR (decision = 'approved' AND reconsiders_review_id < review_id)))
)""",
    """
CREATE TRIGGER review_starts_from_an_open_escalation BEFORE INSERT ON reviews
WHEN NEW.closed_at IS NOT NULL OR NOT EXISTS (
    SELECT 1 FROM actions
    WHERE action_id = NEW.review_id AND ticket_id = NEW.ticket_id
      AND action_type = 'escalation' AND status = 'pending_review')
BEGIN SELECT RAISE(ABORT, 'a review starts from an open escalation of the same ticket'); END""",
    """
CREATE TRIGGER review_closes_when_everything_is_decided BEFORE UPDATE ON reviews
WHEN NEW.closed_at IS NOT NULL AND (
    EXISTS (SELECT 1 FROM review_actions
            WHERE review_id = OLD.review_id AND decision = 'pending')
    OR (NEW.outcome IS NULL) <>
       EXISTS (SELECT 1 FROM review_actions WHERE review_id = OLD.review_id))
BEGIN SELECT RAISE(ABORT, 'a review closes when every action, or a review without actions, is decided'); END""",
    """
CREATE TRIGGER closed_review_is_final BEFORE UPDATE ON reviews
WHEN OLD.closed_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a closed review cannot be changed'); END""",
    """
CREATE TRIGGER review_action_starts_undecided BEFORE INSERT ON review_actions
WHEN NEW.decision <> 'pending' OR EXISTS (
    SELECT 1 FROM reviews WHERE review_id = NEW.review_id AND closed_at IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'an action is proposed undecided, and on an open review'); END""",
    """
CREATE TRIGGER proposal_and_decision_are_final BEFORE UPDATE ON review_actions
WHEN OLD.decision <> 'pending'
  OR NEW.review_id <> OLD.review_id OR NEW.position <> OLD.position
  OR NEW.order_id IS NOT OLD.order_id OR NEW.affected_skus <> OLD.affected_skus
  OR NEW.proposal <> OLD.proposal
BEGIN SELECT RAISE(ABORT, 'a proposal or a decision cannot be changed'); END""",
    # Reviews are history, so nothing is deleted, also not when a review closes. DROP TABLE
    # does not run these triggers, so reset() still works.
    """
CREATE TRIGGER review_cannot_be_deleted BEFORE DELETE ON reviews
BEGIN SELECT RAISE(ABORT, 'a review cannot be deleted'); END""",
    """
CREATE TRIGGER protected_order_cannot_be_deleted BEFORE DELETE ON review_orders
BEGIN SELECT RAISE(ABORT, 'a protected order cannot be deleted'); END""",
    """
CREATE TRIGGER review_action_cannot_be_deleted BEFORE DELETE ON review_actions
BEGIN SELECT RAISE(ABORT, 'a proposed action cannot be deleted'); END""",
    """
CREATE TRIGGER protected_order_cannot_be_changed BEFORE UPDATE ON review_orders
BEGIN SELECT RAISE(ABORT, 'a protected order cannot be changed'); END""",
    # INSERT OR REPLACE deletes the existing row without running the triggers above.
    """
CREATE TRIGGER review_cannot_be_replaced BEFORE INSERT ON reviews
WHEN EXISTS (
    SELECT 1 FROM reviews WHERE review_id = NEW.review_id OR ticket_id = NEW.ticket_id)
BEGIN SELECT RAISE(ABORT, 'this escalation or ticket already has a review'); END""",
    """
CREATE TRIGGER protected_order_is_added_once_and_in_time BEFORE INSERT ON review_orders
WHEN EXISTS (
    SELECT 1 FROM review_orders WHERE review_id = NEW.review_id AND order_id = NEW.order_id)
  OR EXISTS (
    SELECT 1 FROM reviews WHERE review_id = NEW.review_id AND closed_at IS NOT NULL)
BEGIN SELECT RAISE(ABORT, 'the order is already protected, or the review is closed'); END""",
    """
CREATE TRIGGER review_action_cannot_be_replaced BEFORE INSERT ON review_actions
WHEN EXISTS (
    SELECT 1 FROM review_actions WHERE review_id = NEW.review_id AND position = NEW.position)
BEGIN SELECT RAISE(ABORT, 'a proposed action cannot be replaced'); END""",
    # The reviewer relies on these facts. For NULL, "<>" is never true, so the last two may
    # be emptied. The CHECK personal_data_only_while_open permits that only when closing.
    """
CREATE TRIGGER review_facts_cannot_be_changed BEFORE UPDATE ON reviews
WHEN NEW.review_id IS NOT OLD.review_id
  OR NEW.ticket_id IS NOT OLD.ticket_id
  OR NEW.opened_because IS NOT OLD.opened_because
  OR NEW.evidence_problems IS NOT OLD.evidence_problems
  OR NEW.unmatched_order_ids IS NOT OLD.unmatched_order_ids
  OR NEW.customer_email <> OLD.customer_email
  OR NEW.ticket_text <> OLD.ticket_text
BEGIN SELECT RAISE(ABORT, 'what a review was opened with cannot be changed'); END""",
)

# Added after REVIEW_SCHEMA, also by Database.upgrade(). Together these parts guarantee that
# an approval and its recorded actions exist together or not at all, that recorded actions
# never change, and that an escalation cannot be completed without a person.
#
# An approval takes several statements, but a trigger sees only one. The order is therefore:
#     1. review_records  names the actions that will follow, by their future IDs
#     2. actions         are accepted only because of step 1
#     3. review_actions  is approved, which must match steps 1 and 2
#     4. reviews         is closed
# The deferred foreign keys of review_records are checked at the COMMIT, so stopping early
# saves nothing. The upgrade cannot change a trigger later, only add another one.
APPROVAL_SCHEMA = (
    """
CREATE UNIQUE INDEX review_decision_key ON review_actions(review_id, position, decision)""",
    """
CREATE UNIQUE INDEX review_closing_key ON reviews(review_id, closed_at)""",
    """
CREATE TABLE review_records (
    action_id INTEGER PRIMARY KEY REFERENCES actions(action_id) DEFERRABLE INITIALLY DEFERRED,
    review_id INTEGER NOT NULL,
    position  INTEGER NOT NULL,
    decision  TEXT NOT NULL CHECK (decision = 'approved'),
    closed_at TEXT NOT NULL,
    FOREIGN KEY (review_id, position, decision)
        REFERENCES review_actions(review_id, position, decision) DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY (review_id, closed_at)
        REFERENCES reviews(review_id, closed_at) DEFERRABLE INITIALLY DEFERRED
)""",
    # Open escalations from before reviews existed. Filled once, by the upgrade that creates it.
    """
CREATE TABLE historical_escalations (
    action_id     INTEGER PRIMARY KEY REFERENCES actions(action_id),
    resolved_at   TEXT,
    resolver_name TEXT CHECK (trim(resolver_name) <> ''),
    outcome       TEXT CHECK (outcome IN ('referred', 'no_remedy', 'settled_outside')),
    reason        TEXT CHECK (trim(reason) <> ''),
    CONSTRAINT resolved_completely_or_not_at_all
        CHECK ((resolved_at IS NULL) = (resolver_name IS NULL)
           AND (resolved_at IS NULL) = (outcome IS NULL)
           AND (resolved_at IS NULL) = (reason IS NULL))
)""",
    """
CREATE TRIGGER historical_escalations_are_complete BEFORE INSERT ON historical_escalations
BEGIN SELECT RAISE(ABORT, 'only the first upgrade registers historical escalations'); END""",
    """
CREATE TRIGGER historical_escalation_cannot_be_deleted BEFORE DELETE ON historical_escalations
BEGIN SELECT RAISE(ABORT, 'a historical escalation cannot be deleted'); END""",
    """
CREATE TRIGGER historical_escalation_is_resolved_once BEFORE UPDATE ON historical_escalations
WHEN OLD.resolved_at IS NOT NULL OR NEW.action_id IS NOT OLD.action_id
BEGIN SELECT RAISE(ABORT, 'a historical escalation is resolved only once'); END""",
    """
CREATE TRIGGER action_cannot_be_deleted BEFORE DELETE ON actions
BEGIN SELECT RAISE(ABORT, 'a recorded action cannot be deleted'); END""",
    # The one permitted change: an escalation is completed after a person dealt with it.
    """
CREATE TRIGGER action_cannot_be_changed BEFORE UPDATE ON actions
WHEN NEW.action_id IS NOT OLD.action_id
  OR NEW.ticket_id IS NOT OLD.ticket_id
  OR NEW.action_type IS NOT OLD.action_type
  OR NEW.order_id IS NOT OLD.order_id
  OR NEW.sku IS NOT OLD.sku
  OR NEW.amount_inr IS NOT OLD.amount_inr
  OR NEW.reason IS NOT OLD.reason
  OR NEW.created_at IS NOT OLD.created_at
  OR OLD.action_type <> 'escalation'
  OR OLD.status <> 'pending_review'
  OR NEW.status IS NOT 'completed'
  OR NOT (
    EXISTS (SELECT 1 FROM reviews
            WHERE review_id = OLD.action_id AND closed_at IS NOT NULL)
    OR EXISTS (SELECT 1 FROM historical_escalations
               WHERE action_id = OLD.action_id AND resolved_at IS NOT NULL))
BEGIN SELECT RAISE(ABORT, 'a recorded action cannot be changed'); END""",
    # INSERT OR REPLACE deletes the existing row without running the trigger against deletion.
    # record_action recognizes a duplicate by the word UNIQUE.
    """
CREATE TRIGGER action_cannot_be_replaced BEFORE INSERT ON actions
WHEN EXISTS (SELECT 1 FROM actions WHERE action_id = NEW.action_id)
  OR (NEW.action_type IN ('refund', 'replacement', 'return_pickup') AND EXISTS (
    SELECT 1 FROM actions
    WHERE order_id = NEW.order_id AND sku = NEW.sku
      AND action_type IN ('refund', 'replacement', 'return_pickup')))
BEGIN SELECT RAISE(ABORT, 'UNIQUE rule: the action, or a remedy for the item, is already recorded'); END""",
    """
CREATE TRIGGER cancellation_excludes_other_remedies BEFORE INSERT ON actions
WHEN NEW.action_type <> 'escalation' AND EXISTS (
    SELECT 1 FROM actions
    WHERE order_id = NEW.order_id AND action_type <> 'escalation'
      AND (action_type = 'cancellation' OR NEW.action_type = 'cancellation'))
BEGIN SELECT RAISE(ABORT, 'an order has either one cancellation or other remedies'); END""",
    """
CREATE TRIGGER remedy_under_review_needs_an_approval BEFORE INSERT ON actions
WHEN NEW.action_type <> 'escalation' AND (
    EXISTS (SELECT 1 FROM actions
            WHERE action_type = 'escalation' AND (
                ticket_id = NEW.ticket_id
                OR (order_id = NEW.order_id AND status = 'pending_review')))
    OR EXISTS (SELECT 1 FROM review_orders o JOIN reviews r ON r.review_id = o.review_id
               WHERE o.order_id = NEW.order_id AND r.closed_at IS NULL))
  AND NOT EXISTS (
    SELECT 1 FROM review_records l
    JOIN reviews r ON r.review_id = l.review_id
    JOIN review_actions p ON p.review_id = l.review_id AND p.position = l.position
    WHERE l.action_id = NEW.action_id
      AND r.ticket_id = NEW.ticket_id
      AND p.order_id = NEW.order_id
      AND json_extract(p.proposal, '$.action_type') = NEW.action_type
      AND ((NEW.action_type = 'cancellation' AND NEW.sku IS NULL)
           OR NEW.sku IN (SELECT value FROM json_each(p.affected_skus))))
BEGIN SELECT RAISE(ABORT, 'the ticket or order is under review, so a remedy needs an approval'); END""",
    # Without foreign keys, nothing would be checked at the COMMIT. They cannot be switched
    # off inside a transaction.
    """
CREATE TRIGGER review_record_starts_an_approval BEFORE INSERT ON review_records
WHEN (SELECT foreign_keys FROM pragma_foreign_keys) <> 1
  OR EXISTS (SELECT 1 FROM actions WHERE action_id = NEW.action_id)
  OR EXISTS (SELECT 1 FROM review_records WHERE action_id = NEW.action_id)
  OR NOT EXISTS (
    SELECT 1 FROM reviews r JOIN review_actions p ON p.review_id = r.review_id
    WHERE r.review_id = NEW.review_id AND p.position = NEW.position
      AND r.closed_at IS NULL AND p.decision = 'pending'
      AND json_array_length(r.evidence_problems) = 0)
BEGIN SELECT RAISE(ABORT, 'an approval cannot start here'); END""",
    """
CREATE TRIGGER review_record_cannot_be_deleted BEFORE DELETE ON review_records
BEGIN SELECT RAISE(ABORT, 'the link between an approval and its action cannot be deleted'); END""",
    """
CREATE TRIGGER review_record_cannot_be_changed BEFORE UPDATE ON review_records
BEGIN SELECT RAISE(ABORT, 'the link between an approval and its action cannot be changed'); END""",
    """
CREATE TRIGGER approval_needs_sound_evidence BEFORE UPDATE ON review_actions
WHEN NEW.decision = 'approved' AND EXISTS (
    SELECT 1 FROM reviews
    WHERE review_id = NEW.review_id AND json_array_length(evidence_problems) > 0)
BEGIN SELECT RAISE(ABORT, 'evidence problems rule out an approval'); END""",
    """
CREATE TRIGGER approval_matches_its_recorded_actions BEFORE UPDATE ON review_actions
WHEN NEW.decision = 'approved' AND (
    json_array_length(NEW.recorded_action_ids) <> (
        SELECT COUNT(*) FROM review_records
        WHERE review_id = NEW.review_id AND position = NEW.position)
    OR EXISTS (
        SELECT action_id FROM review_records
        WHERE review_id = NEW.review_id AND position = NEW.position
        EXCEPT
        SELECT a.action_id FROM json_each(NEW.recorded_action_ids) j
        JOIN actions a ON a.action_id = j.value
        JOIN reviews r ON r.review_id = NEW.review_id AND r.ticket_id = a.ticket_id
        WHERE j.type = 'integer' AND a.order_id = NEW.order_id AND a.status = 'completed'
          AND a.action_type = json_extract(NEW.proposal, '$.action_type'))
    OR NEW.approved_amount_inr <> (
        SELECT COALESCE(SUM(amount_inr), 0) FROM actions
        WHERE action_id IN (SELECT value FROM json_each(NEW.recorded_action_ids))))
BEGIN SELECT RAISE(ABORT, 'the approval does not match its recorded actions'); END""",
)

# Added after APPROVAL_SCHEMA. An earlier decision against a remedy is remembered, but it is not
# irreversible: a new review can approve it, if a person reconsiders the decision and says why.
#
# Both triggers find the same decisions as app/decision_history.py: those of closed reviews about
# the same item, about the whole order, or about a request whose order was unclear.
DECISION_SCHEMA = (
    # Only the latest decision can be reconsidered. If it is in a newer review, that is refused by
    # the CHECK that a review can only reconsider an older one. What was settled outside the
    # system must not be paid again.
    """
CREATE TRIGGER approval_reconsiders_the_latest_decision BEFORE UPDATE ON review_actions
WHEN NEW.decision = 'approved' AND OLD.decision IS NOT 'approved' AND (
  NEW.reconsiders_review_id IS NOT (
    SELECT MAX(r.review_id) FROM reviews r LEFT JOIN review_actions p ON p.review_id = r.review_id
    WHERE r.closed_at IS NOT NULL AND p.decision IS NOT 'approved' AND (
      (p.order_id = NEW.order_id AND (json_array_length(NEW.affected_skus) = 0 OR json_array_length(p.affected_skus) = 0
        OR EXISTS (SELECT value FROM json_each(p.affected_skus)
                   INTERSECT SELECT value FROM json_each(NEW.affected_skus))))
      OR (p.order_id IS NULL AND EXISTS (
        SELECT 1 FROM review_orders
        WHERE review_id = r.review_id AND order_id = NEW.order_id))))
  OR trim(NEW.reconsideration_reason, char(9, 10, 11, 12, 13, 32)) = ''
  OR EXISTS (
    SELECT 1 FROM reviews r LEFT JOIN review_actions p ON p.review_id = r.review_id
    WHERE r.closed_at IS NOT NULL AND p.decision IS NOT 'approved' AND (
      (p.order_id = NEW.order_id AND (json_array_length(NEW.affected_skus) = 0 OR json_array_length(p.affected_skus) = 0
        OR EXISTS (SELECT value FROM json_each(p.affected_skus)
                   INTERSECT SELECT value FROM json_each(NEW.affected_skus))))
      OR (p.order_id IS NULL AND EXISTS (
        SELECT 1 FROM review_orders
        WHERE review_id = r.review_id AND order_id = NEW.order_id)))
      AND p.order_id IS NOT NULL AND p.outcome = 'settled_outside'))
BEGIN SELECT RAISE(ABORT, 'an approval must reconsider the latest decision against it'); END""",
    """
CREATE TRIGGER decision_against_a_remedy_is_remembered BEFORE INSERT ON actions
WHEN NEW.action_type <> 'escalation'
  AND NOT EXISTS (SELECT 1 FROM review_records WHERE action_id = NEW.action_id)
  AND EXISTS (
    SELECT 1 FROM reviews r LEFT JOIN review_actions p ON p.review_id = r.review_id
    WHERE r.closed_at IS NOT NULL AND p.decision IS NOT 'approved' AND (
      (p.order_id = NEW.order_id AND (NEW.sku IS NULL OR json_array_length(p.affected_skus) = 0
        OR NEW.sku IN (SELECT value FROM json_each(p.affected_skus))))
      OR (p.order_id IS NULL AND EXISTS (
        SELECT 1 FROM review_orders
        WHERE review_id = r.review_id AND order_id = NEW.order_id))))
BEGIN SELECT RAISE(ABORT, 'a person decided against this before, so it needs a new review'); END""",
)

# Stored in the header of the file (PRAGMA user_version). It is 0 in a database from before
# APPROVAL_SCHEMA, and 1 from before DECISION_SCHEMA. It survives if tables are deleted, so a
# damaged database is not mistaken for an old one.
SCHEMA_VERSION = 2
FIRST_REVIEW_TABLES = {"reviews", "review_orders", "review_actions"}
APPROVAL_TABLES = {"review_records", "historical_escalations"}


class DatabaseError(RuntimeError):
    """The database could not complete the operation."""


class DuplicateActionError(DatabaseError):
    """This item already has a refund, replacement or return pickup."""


class InvalidActionError(DatabaseError):
    """The action refers to missing data or an order in the wrong state."""


class InvalidReviewError(DatabaseError):
    """The review contradicts itself or the stored data, or the ticket already has one."""


class Database:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, then close.

        One connection per operation keeps this safe across FastAPI's threads.
        """
        # as_uri() also escapes characters such as "?" in folder names.
        target = f"{self.path.absolute().as_uri()}?mode=ro" if read_only else self.path
        try:
            connection = sqlite3.connect(target, uri=read_only, timeout=10)
        except sqlite3.OperationalError as error:
            raise DatabaseError(f"Cannot open the database at {self.path}: {error}") from error
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        except sqlite3.IntegrityError:
            raise  # callers turn this into a specific error
        except sqlite3.Error as error:
            # Resetting would delete the data of a database that only needs new tables.
            # In a trigger, SQLite writes "main." before the name.
            missing = str(error).removeprefix("no such table: ").removeprefix("main.")
            option = "--upgrade" if missing in FIRST_REVIEW_TABLES | APPROVAL_TABLES else "--reset"
            raise DatabaseError(
                f"Database operation failed: {error}. "
                f"If it is not set up yet, run: python -m app.database {option}"
            ) from error
        finally:
            connection.close()

    # --- Setup ----------------------------------------------------------------

    def reset(self, orders: list[Order], prior_actions: list[NewAction]) -> None:
        """Replace all data with the given orders and earlier actions."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                "DROP TABLE IF EXISTS review_records;"
                "DROP TABLE IF EXISTS historical_escalations;"
                "DROP TABLE IF EXISTS review_actions;"
                "DROP TABLE IF EXISTS review_orders;"
                "DROP TABLE IF EXISTS reviews;"
                "DROP TABLE IF EXISTS actions;"
                "DROP TABLE IF EXISTS order_items;"
                "DROP TABLE IF EXISTS orders;" + SCHEMA
                + ";".join(REVIEW_SCHEMA + APPROVAL_SCHEMA + DECISION_SCHEMA)
                + f"; PRAGMA user_version = {SCHEMA_VERSION}"
            )
            for order in orders:
                self._insert_order(connection, order)
        for action in prior_actions:
            self.record_action(action)

    def upgrade(self) -> list[str]:
        """Add the parts for reviews that are missing. Returns the names of what was added.

        Existing tables and rows are never changed. Everything happens in one transaction, so
        a failure leaves the database as it was.

        A genuinely older database gets everything, and its open escalations without a review
        are registered as historical. That happens only once. In a database that was upgraded
        before, a missing trigger or index is restored, but a missing table is an error: its
        rows are lost, and an empty table would hide that. A part of the same name with a
        different definition is also an error.
        """
        with self.transaction() as tx, tx._connect() as connection:
            existing = _definitions(connection)
            if missing := {"orders", "order_items", "actions"} - existing.keys():
                raise DatabaseError(
                    f"{self.path} is not a ShopSense database: it has no {', '.join(sorted(missing))}."
                )
            expected = _expected_review_schema()
            for name, (definition, _) in expected.items():
                if name in existing and existing[name] != definition:
                    raise DatabaseError(
                        f"'{name}' already exists with a different definition. Nothing was changed."
                    )
            version = _schema_version(connection)
            _check_not_damaged(version, existing.keys(), expected.keys())

            added = []
            for name, (_, statement) in expected.items():
                if name in existing:
                    continue
                # Not executescript(), which would save everything done so far.
                connection.execute(statement)
                if name == "historical_escalations":  # before its trigger closes the list
                    connection.execute(
                        """INSERT INTO historical_escalations (action_id)
                           SELECT action_id FROM actions
                           WHERE action_type = ? AND status = ?
                             AND action_id NOT IN (SELECT review_id FROM reviews)""",
                        (ActionType.ESCALATION.value, ActionStatus.PENDING_REVIEW.value),
                    )
                added.append(name)
            if version < SCHEMA_VERSION:
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        return added

    def schema_version(self) -> int:
        """See SCHEMA_VERSION. A lower number means that upgrade() has something to add."""
        with self._connect() as connection:
            return _schema_version(connection)

    @staticmethod
    def _insert_order(connection: sqlite3.Connection, order: Order) -> None:
        row = order.model_dump(mode="json", exclude={"items"})
        connection.execute(
            """INSERT INTO orders VALUES (
                :order_id, :customer_name, :customer_email, :status, :payment_method,
                :order_date, :expected_delivery, :shipped_date, :delivered_date,
                :tracking_number)""",
            row,
        )
        connection.executemany(
            """INSERT INTO order_items VALUES (
                :order_id, :sku, :name, :category, :quantity, :unit_price_inr, :returnable)""",
            [{"order_id": order.order_id, **item.model_dump()} for item in order.items],
        )

    # --- Orders ---------------------------------------------------------------

    def get_order(self, order_id: str) -> Order | None:
        """Return the order, or None if it does not exist."""
        order_id = normalize_order_id(order_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if row is None:
                return None
            items = connection.execute(
                """SELECT sku, name, category, quantity, unit_price_inr, returnable
                   FROM order_items WHERE order_id = ? ORDER BY rowid""",
                (order_id,),
            ).fetchall()
        return Order(**dict(row), items=[OrderItem(**dict(item)) for item in items])

    # --- Actions --------------------------------------------------------------

    def record_action(self, action: NewAction) -> ActionRecord:
        """Save an action. A cancellation also updates the order's status.

        This protects data integrity only. Whether the action is ALLOWED by
        store policy is decided by the policy rules before this is called.
        """
        status = (
            ActionStatus.PENDING_REVIEW
            if action.action_type == ActionType.ESCALATION
            else ActionStatus.COMPLETED
        )
        created_at = datetime.now(UTC)
        try:
            with self._connect() as connection:
                if action.action_type == ActionType.CANCELLATION:
                    self._cancel_order(connection, action.order_id)
                action_id = self._insert_action(connection, action, status, created_at)
        except sqlite3.IntegrityError as error:
            if "UNIQUE" in str(error):
                raise DuplicateActionError(
                    f"{action.order_id} item {action.sku} already has a refund, "
                    "replacement or return pickup."
                ) from error
            if "FOREIGN KEY" in str(error):
                raise InvalidActionError(
                    f"No such order or item: {action.order_id} / {action.sku}"
                ) from error
            raise InvalidActionError(f"{action.order_id or action.ticket_id}: {error}.") from error
        return ActionRecord(
            **action.model_dump(), action_id=action_id, status=status, created_at=created_at
        )

    @staticmethod
    def _insert_action(
        connection: sqlite3.Connection,
        action: NewAction,
        status: ActionStatus,
        created_at: datetime,
        action_id: int | None = None,
    ) -> int:
        """Return the action_id. Without one, SQLite chooses the next."""
        cursor = connection.execute(
            """INSERT INTO actions
               (action_id, ticket_id, action_type, order_id, sku, amount_inr, reason, status,
                created_at)
               VALUES (:action_id, :ticket_id, :action_type, :order_id, :sku, :amount_inr, :reason,
                       :status, :created_at)""",
            {
                **action.model_dump(mode="json"),
                "action_id": action_id,
                "status": status.value,
                "created_at": created_at.isoformat(),
            },
        )
        return cursor.lastrowid

    @staticmethod
    def _cancel_order(connection: sqlite3.Connection, order_id: str) -> None:
        # Checking and changing the status in one statement means an order that
        # has just been dispatched, or already cancelled, cannot be cancelled.
        cursor = connection.execute(
            "UPDATE orders SET status = ? WHERE order_id = ? AND status = ?",
            (OrderStatus.CANCELLED.value, order_id, OrderStatus.PROCESSING.value),
        )
        if cursor.rowcount == 0:
            raise InvalidActionError(f"{order_id} is not awaiting dispatch, so it cannot be cancelled.")

    def list_actions(
        self, *, order_id: str | None = None, ticket_id: str | None = None
    ) -> list[ActionRecord]:
        """Return actions, oldest first, optionally for one order or ticket."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM actions
                   WHERE (:order_id IS NULL OR order_id = :order_id)
                     AND (:ticket_id IS NULL OR ticket_id = :ticket_id)
                   ORDER BY action_id""",
                {
                    "order_id": normalize_order_id(order_id) if order_id else None,
                    "ticket_id": ticket_id,
                },
            ).fetchall()
        return [ActionRecord(**dict(row)) for row in rows]

    def total_returned_inr(self, order_id: str) -> int:
        """Money already returned on an order. Used for the per-order limit."""
        return sum(action.amount_inr for action in self.list_actions(order_id=order_id))

    # --- Human reviews --------------------------------------------------------
    #
    # These methods store and read reviews. Who may decide what is not judged here.

    def save_review(self, review: NewReview) -> ReviewRecord:
        """Save a review for an escalation that is already recorded: all of it, or nothing.

        Call this in the transaction that records the escalation, so that neither is saved
        without the other.
        """
        try:
            with self._connect() as connection:
                self._check_items_exist(connection, review)
                connection.execute(
                    """INSERT INTO reviews
                       (review_id, ticket_id, opened_because, evidence_problems,
                        unmatched_order_ids, customer_email, ticket_text)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        review.review_id,
                        review.ticket_id,
                        review.opened_because,
                        _to_json(review.evidence_problems),
                        _to_json(review.unmatched_order_ids),
                        review.customer_email,
                        review.ticket_text,
                    ),
                )
                connection.executemany(
                    "INSERT INTO review_orders (review_id, order_id, reason) VALUES (?, ?, ?)",
                    [(review.review_id, o.order_id, o.reason.value) for o in review.orders],
                )
                connection.executemany(
                    """INSERT INTO review_actions
                       (review_id, position, order_id, affected_skus, proposal)
                       VALUES (?, ?, ?, ?, ?)""",
                    [
                        (
                            review.review_id,
                            position,
                            action.order_id,
                            _to_json(action.affected_skus),
                            _to_json(action.proposal),
                        )
                        for position, action in enumerate(review.actions, start=1)
                    ],
                )
                return self._read_reviews(connection, "review_id = ?", review.review_id)[0]
        except sqlite3.IntegrityError as error:
            raise InvalidReviewError(
                f"The review of {review.ticket_id} was not saved: {error}"
            ) from error

    @staticmethod
    def _check_items_exist(connection: sqlite3.Connection, review: NewReview) -> None:
        """The items are stored as a list, so a foreign key cannot check them."""
        for action in review.actions:
            rows = connection.execute(
                "SELECT sku FROM order_items WHERE order_id = ?", (action.order_id,)
            )
            if unknown := set(action.affected_skus) - {row["sku"] for row in rows}:
                raise InvalidReviewError(
                    f"{action.order_id} has no item {', '.join(sorted(unknown))}."
                )

    def close_review(self, closing: ReviewClosing) -> ReviewRecord:
        """Save the decisions of a person and close the review: all of it, or nothing.

        This stores a decision and its actions. It does not check policy, amounts or whether the
        facts have changed since the reviewer saw them. That must happen before, in the same
        transaction. Nothing that a model controls may call this.
        """
        closed_at = datetime.now(UTC)
        try:
            with self._connect() as connection:
                if not connection.in_transaction:  # take the right to write before reading
                    connection.execute("BEGIN IMMEDIATE")
                _check_protections(connection)
                self._check_can_be_closed(connection, closing)
                for decision in closing.decisions:
                    self._save_decision(connection, closing.review_id, decision, closed_at)
                connection.execute(
                    """UPDATE reviews
                       SET closed_at = ?, reviewer_name = ?, fingerprint = ?, outcome = ?,
                           reason = ?, customer_email = NULL, ticket_text = NULL
                       WHERE review_id = ?""",
                    (
                        closed_at.isoformat(),
                        closing.reviewer_name,
                        closing.fingerprint,
                        closing.outcome,
                        closing.reason,
                        closing.review_id,
                    ),
                )
                connection.execute(
                    "UPDATE actions SET status = ? WHERE action_id = ?",
                    (ActionStatus.COMPLETED.value, closing.review_id),
                )
                return self._read_reviews(connection, "review_id = ?", closing.review_id)[0]
        except sqlite3.IntegrityError as error:
            raise InvalidReviewError(
                f"Review {closing.review_id} was not closed: {error}. Nothing was saved."
            ) from error

    def _check_can_be_closed(self, connection: sqlite3.Connection, closing: ReviewClosing) -> None:
        """The review is open, and every proposal is decided exactly once."""
        found = self._read_reviews(connection, "review_id = ?", closing.review_id)
        review = next(iter(found), None)
        if review is None:
            raise InvalidReviewError(f"There is no review {closing.review_id}.")
        if review.closed_at is not None:
            raise InvalidReviewError(f"Review {closing.review_id} is already closed.")
        proposed = {action.position for action in review.actions}
        decided = {decision.position for decision in closing.decisions}  # each only once
        if missing := proposed - decided:
            raise InvalidReviewError(f"Proposal {_numbers(missing)} is not decided.")
        if unknown := decided - proposed:
            raise InvalidReviewError(f"Review {closing.review_id} has no proposal {_numbers(unknown)}.")

    def _save_decision(
        self,
        connection: sqlite3.Connection,
        review_id: int,
        decision: ProposalDecision,
        closed_at: datetime,
    ) -> None:
        """Record the actions of an approval, then the decision. See APPROVAL_SCHEMA."""
        [last_id] = connection.execute("SELECT COALESCE(MAX(action_id), 0) FROM actions").fetchone()
        action_ids = [last_id + number for number, _ in enumerate(decision.actions, start=1)]
        connection.executemany(
            """INSERT INTO review_records (action_id, review_id, position, decision, closed_at)
               VALUES (?, ?, ?, 'approved', ?)""",
            [(i, review_id, decision.position, closed_at.isoformat()) for i in action_ids],
        )
        for action_id, action in zip(action_ids, decision.actions, strict=True):
            if action.action_type == ActionType.CANCELLATION:
                self._cancel_order(connection, action.order_id)
            self._insert_action(connection, action, ActionStatus.COMPLETED, closed_at, action_id)
        connection.execute(
            """UPDATE review_actions
               SET decision = ?, outcome = ?, reason = ?, reconsiders_review_id = ?,
                   reconsideration_reason = ?, approved_amount_inr = ?, recorded_action_ids = ?
               WHERE review_id = ? AND position = ?""",
            (
                decision.decision.value,
                decision.outcome,
                decision.reason,
                decision.reconsiders_review_id,
                decision.reconsideration_reason,
                sum(action.amount_inr for action in decision.actions),
                _to_json(action_ids),
                review_id,
                decision.position,
            ),
        )

    def get_review(self, review_id: int) -> ReviewRecord | None:
        """Return the review, or None if it does not exist."""
        with self._connect() as connection:
            return next(iter(self._read_reviews(connection, "review_id = ?", review_id)), None)

    def list_open_reviews(self, *, order_id: str | None = None) -> list[ReviewRecord]:
        """Return open reviews, oldest first, optionally only those protecting an order."""
        with self._connect() as connection:
            if order_id is None:
                return self._read_reviews(connection, "closed_at IS NULL")
            return self._read_reviews(
                connection,
                """closed_at IS NULL
                   AND review_id IN (SELECT review_id FROM review_orders WHERE order_id = ?)""",
                normalize_order_id(order_id),
            )

    def list_reviews_of_order(self, order_id: str) -> list[ReviewRecord]:
        """Return open and closed reviews that protect the order or propose something on it."""
        order_id = normalize_order_id(order_id)
        with self._connect() as connection:
            return self._read_reviews(
                connection,
                """(review_id IN (SELECT review_id FROM review_orders WHERE order_id = ?)
                    OR review_id IN (SELECT review_id FROM review_actions WHERE order_id = ?))""",
                order_id,
                order_id,
            )

    def check_protections(self) -> int:
        """Check every table, index and trigger that protects saved results. Never writes.

        Each must exist with exactly the expected definition, so a trigger that was replaced
        by a weaker one is noticed too. Returns the number of triggers.
        """
        with self.snapshot() as snapshot, snapshot._connect() as connection:
            _check_protections(connection)
            existing, expected = _definitions(connection), _expected_indexes()
            if missing := [name for name, sql in expected.items() if existing.get(name) != sql]:
                raise DatabaseError(
                    f"The database lacks {missing[0]}, which prevents a second refund for the same "
                    "item. It must not be used. Restore a backup."
                )
            [count] = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'"
            ).fetchone()
        return count

    def list_escalations_without_review(self) -> list[ActionRecord]:
        """Return open escalations that have no review, such as those from before reviews.

        They are only reported. Their reason is never searched for order IDs.
        """
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM actions
                   WHERE action_type = ? AND status = ?
                     AND action_id NOT IN (SELECT review_id FROM reviews)
                   ORDER BY action_id""",
                (ActionType.ESCALATION.value, ActionStatus.PENDING_REVIEW.value),
            ).fetchall()
        return [ActionRecord(**dict(row)) for row in rows]

    @staticmethod
    def _read_reviews(
        connection: sqlite3.Connection, condition: str, *values: object
    ) -> list[ReviewRecord]:
        """condition is always one of the fixed texts above, never input."""
        reviews = []
        for row in connection.execute(
            f"SELECT * FROM reviews WHERE {condition} ORDER BY review_id", values
        ).fetchall():
            orders = connection.execute(
                "SELECT order_id, reason FROM review_orders WHERE review_id = ? ORDER BY rowid",
                (row["review_id"],),
            )
            actions = connection.execute(
                "SELECT * FROM review_actions WHERE review_id = ? ORDER BY position",
                (row["review_id"],),
            )
            reviews.append(
                ReviewRecord(
                    **_from_row(row),
                    orders=[ProtectedOrder(**dict(order)) for order in orders],
                    actions=[
                        ReviewAction(**_from_row(action, leave_out="review_id"))
                        for action in actions
                    ],
                )
            )
        return reviews

    # --- Several steps as one -------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator["Database"]:
        """Do several steps as one: either all of them are saved, or none.

        Use only the object that this gives you. It has the same methods, and they all share
        one connection:

            with database.transaction() as tx:
                history = tx.list_actions(order_id=order_id)
                tx.record_action(action)

        IMMEDIATE takes the right to write before the first read. Other writers, also in
        other processes, wait until the block ends, so nothing can change in between. After
        waiting too long they get a DatabaseError.
        """
        self._check_exists()  # connecting would create an empty file
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            transaction = _Transaction(self.path, connection)
            yield transaction
            if transaction.failed:  # somebody caught the error of a step and carried on
                raise DatabaseError("A step of the transaction failed, so nothing was saved.")

    @contextmanager
    def snapshot(self) -> Iterator["Database"]:
        """Read the database as it is at one moment. Nothing can be written.

        Use only the object that this gives you. Its methods share one read-only connection
        and one read transaction. The first read fixes the moment, and everything read later
        in the block is from that moment, whatever others save meanwhile. Depending on the
        journal mode, others may have to wait until the block ends, so keep it short.

        Inside a transaction or snapshot, this reads within that one. See _Transaction.
        """
        self._check_exists()
        with self._connect(read_only=True) as connection:
            connection.execute("BEGIN")
            yield _Transaction(self.path, connection)

    def _check_exists(self) -> None:
        if not self.path.exists():
            raise DatabaseError(
                f"There is no database at {self.path}. Run: python -m app.database --reset"
            )


class _Transaction(Database):
    """A Database whose methods all use the one connection of an open transaction or snapshot."""

    def __init__(self, path: Path, connection: sqlite3.Connection):
        super().__init__(path)
        self._connection = connection
        self.failed = False

    @contextmanager
    def _connect(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        """Give the shared connection. Saving and closing is left to the transaction."""
        try:
            yield self._connection
        except BaseException:
            self.failed = True
            raise

    @contextmanager
    def snapshot(self) -> Iterator["Database"]:
        """Read within this transaction, including what it has not saved yet.

        Until the block ends, SQLite refuses to write on this connection. Trying it fails
        the whole transaction.
        """
        [was_read_only] = self._connection.execute("PRAGMA query_only").fetchone()
        self._connection.execute("PRAGMA query_only = ON")
        try:
            yield self
        finally:
            self._connection.execute(f"PRAGMA query_only = {was_read_only}")

    def reset(self, orders: list[Order], prior_actions: list[NewAction]) -> None:
        raise DatabaseError("The database cannot be reset inside a transaction.")


# --- Helpers ------------------------------------------------------------------

_JSON_COLUMNS = {
    "evidence_problems",
    "unmatched_order_ids",
    "affected_skus",
    "proposal",
    "recorded_action_ids",
}


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _from_row(row: sqlite3.Row, *, leave_out: str | None = None) -> dict:
    return {
        name: json.loads(row[name]) if name in _JSON_COLUMNS else row[name]
        for name in row.keys()  # noqa: SIM118 (looping over a Row gives its values)
        if name != leave_out
    }


def _definitions(connection: sqlite3.Connection) -> dict[str, str]:
    """Every table, trigger and so on with the statement that created it."""
    rows = connection.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")
    return {name: " ".join(sql.split()) for name, sql in rows}


def _schema_version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def _parts_after(version: int, expected: Collection[str]) -> list[str]:
    """The parts that a database of this version does not have yet."""
    known = {0: len(REVIEW_SCHEMA), 1: len(REVIEW_SCHEMA + APPROVAL_SCHEMA)}
    return list(expected)[known.get(version, len(expected)) :]


def _check_not_damaged(version: int, existing: Collection[str], expected: Collection[str]) -> None:
    """Tell an older database from one that has lost something."""
    if version > SCHEMA_VERSION:
        raise DatabaseError(
            f"This database has version {version}, but this program knows only {SCHEMA_VERSION}. "
            "Nothing was changed."
        )
    if set(_parts_after(version, expected)) & set(existing):
        raise DatabaseError(
            "This database contains parts of an upgrade, but is not marked as upgraded to it. "
            "Nothing was changed. Check it, or use a backup."
        )
    tables = FIRST_REVIEW_TABLES if version == 0 else FIRST_REVIEW_TABLES | APPROVAL_TABLES
    was_upgraded = version > 0 or bool(set(expected) & set(existing))
    if was_upgraded and (lost := tables - set(existing)):
        raise DatabaseError(
            f"This database was upgraded before, but has lost {', '.join(sorted(lost))}. An empty "
            "table would hide that, so nothing was changed. Use a backup."
        )


def _check_protections(connection: sqlite3.Connection) -> None:
    """A decision is stored only if every table and trigger that protects it is there."""
    existing = _definitions(connection)
    expected = _expected_review_schema()
    if missing := [name for name, (sql, _) in expected.items() if existing.get(name) != sql]:
        raise DatabaseError(
            f"The database lacks {len(missing)} part(s) that protect decisions, such as "
            f"{missing[0]}. Nothing was saved. Run: python -m app.database --upgrade"
        )


def _numbers(positions: Collection[int]) -> str:
    return ", ".join(map(str, sorted(positions)))


def _expected_indexes() -> dict[str, str]:
    """The indexes of SCHEMA. An upgrade does not add them, because every version has them."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(SCHEMA)
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL")
        definitions = _definitions(connection)
        return {name: definitions[name] for [name] in rows}
    finally:
        connection.close()


def _expected_review_schema() -> dict[str, tuple[str, str]]:
    """The definition and statement for each part that belongs to reviews, in order."""
    expected = {}
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(SCHEMA)
        before = _definitions(connection)
        for statement in REVIEW_SCHEMA + APPROVAL_SCHEMA + DECISION_SCHEMA:
            connection.execute(statement)
            after = _definitions(connection)
            [name] = after.keys() - before.keys()
            expected[name] = (after[name], statement)
            before = after
    finally:
        connection.close()
    return expected


def get_database() -> Database:
    return Database(get_settings().database_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or upgrade the demo database.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--reset", action="store_true", help="replace any existing data")
    options.add_argument(
        "--upgrade", action="store_true", help="add missing tables and keep all existing data"
    )
    args = parser.parse_args()

    database = get_database()
    if args.upgrade:
        _upgrade(database)
        return
    if database.path.exists() and not args.reset:
        parser.error(f"{database.path} already exists. Add --reset to replace it.")
    orders, prior_actions = load_orders(), load_prior_actions()
    database.reset(orders, prior_actions)
    print(f"Created {database.path} with {len(orders)} orders and {len(prior_actions)} earlier action(s).")


def _upgrade(database: Database) -> None:
    if not database.path.exists():
        sys.exit(
            f"There is no database at {database.path}, so there is nothing to upgrade. "
            "Create one with: python -m app.database --reset"
        )
    try:
        version = database.schema_version()
        added = database.upgrade()
        waiting = database.list_escalations_without_review()
    except DatabaseError as error:
        sys.exit(
            f"Upgrade failed: {error}\n"
            "Your existing data was not changed. Do not use --reset to solve this: it deletes the data."
        )
    print(f"Added to {database.path}: {', '.join(added)}" if added else "Already up to date.")
    # A normal upgrade adds only what is newer than the database.
    if version > 0 and set(added) - set(_parts_after(version, _expected_review_schema())):
        print(
            "WARNING: these protections had been removed from an upgraded database. "
            "Rows may have been changed meanwhile, so please check them."
        )
    if waiting:
        print(f"{len(waiting)} open escalation(s) without a review. They were not changed:")
    if waiting and "historical_escalations" in added:
        print("They are older than this upgrade and were registered as historical.")
    for escalation in waiting:
        print(
            f"  action {escalation.action_id}, ticket {escalation.ticket_id}, "
            f"order {escalation.order_id or 'not linked'}"
        )


if __name__ == "__main__":
    main()
