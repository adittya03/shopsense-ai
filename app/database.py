"""SQLite storage for the mock orders and the actions taken on them.

Create or reset the demo database:

    python -m app.database --reset
"""

import argparse
import sqlite3
from collections.abc import Iterator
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
    Order,
    OrderItem,
    OrderStatus,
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


class DatabaseError(RuntimeError):
    """The database could not complete the operation."""


class DuplicateActionError(DatabaseError):
    """This item already has a refund, replacement or return pickup."""


class InvalidActionError(DatabaseError):
    """The action refers to missing data or an order in the wrong state."""


class Database:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, then close.

        One connection per operation keeps this safe across FastAPI's threads.
        """
        try:
            connection = sqlite3.connect(self.path, timeout=10)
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
            raise DatabaseError(
                f"Database operation failed: {error}. "
                "If it is not set up yet, run: python -m app.database --reset"
            ) from error
        finally:
            connection.close()

    # --- Setup ----------------------------------------------------------------

    def reset(self, orders: list[Order], prior_actions: list[NewAction]) -> None:
        """Replace all data with the given orders and earlier actions."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                "DROP TABLE IF EXISTS actions;"
                "DROP TABLE IF EXISTS order_items;"
                "DROP TABLE IF EXISTS orders;" + SCHEMA
            )
            for order in orders:
                self._insert_order(connection, order)
        for action in prior_actions:
            self.record_action(action)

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
                cursor = connection.execute(
                    """INSERT INTO actions
                       (ticket_id, action_type, order_id, sku, amount_inr, reason, status, created_at)
                       VALUES (:ticket_id, :action_type, :order_id, :sku, :amount_inr, :reason,
                               :status, :created_at)""",
                    {
                        **action.model_dump(mode="json"),
                        "status": status.value,
                        "created_at": created_at.isoformat(),
                    },
                )
        except sqlite3.IntegrityError as error:
            if "UNIQUE" in str(error):
                raise DuplicateActionError(
                    f"{action.order_id} item {action.sku} already has a refund, "
                    "replacement or return pickup."
                ) from error
            raise InvalidActionError(
                f"No such order or item: {action.order_id} / {action.sku}"
            ) from error
        return ActionRecord(
            **action.model_dump(), action_id=cursor.lastrowid, status=status, created_at=created_at
        )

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


def get_database() -> Database:
    return Database(get_settings().database_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the demo database.")
    parser.add_argument("--reset", action="store_true", help="replace any existing data")
    args = parser.parse_args()

    database = get_database()
    if database.path.exists() and not args.reset:
        parser.error(f"{database.path} already exists. Add --reset to replace it.")
    orders, prior_actions = load_orders(), load_prior_actions()
    database.reset(orders, prior_actions)
    print(f"Created {database.path} with {len(orders)} orders and {len(prior_actions)} earlier action(s).")


if __name__ == "__main__":
    main()
