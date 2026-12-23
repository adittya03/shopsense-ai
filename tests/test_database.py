from concurrent.futures import ThreadPoolExecutor

import pytest

from app.database import Database, DatabaseError, DuplicateActionError, InvalidActionError
from app.sample_data import load_orders, load_prior_actions
from app.schemas import ActionStatus, ActionType, NewAction, OrderStatus


def action(kind, order_id="SS-1042", sku="HM-LMP-01", amount=0, ticket_id="T-1"):
    return NewAction(
        ticket_id=ticket_id, action_type=kind, order_id=order_id, sku=sku, amount_inr=amount, reason="test"
    )


def test_every_order_is_stored_and_read_back_unchanged(database):
    for order in load_orders():
        assert database.get_order(order.order_id) == order


def test_lookup_accepts_other_id_formats(database):
    assert database.get_order("ss1042").order_id == "SS-1042"


@pytest.mark.parametrize("order_id", ["SS-9999", "", "'; DROP TABLE orders; --"])
def test_unknown_order_returns_none(database, order_id):
    assert database.get_order(order_id) is None
    assert database.get_order("SS-1042") is not None


def test_refund_is_recorded(database):
    record = database.record_action(action(ActionType.REFUND, amount=1799))
    assert record.status == ActionStatus.COMPLETED
    assert database.list_actions(ticket_id="T-1") == [record]
    assert database.total_returned_inr("SS-1042") == 1799


@pytest.mark.parametrize("second", [ActionType.REFUND, ActionType.REPLACEMENT, ActionType.RETURN_PICKUP])
def test_an_item_can_have_only_one_outcome(database, second):
    database.record_action(action(ActionType.REFUND, amount=1799))
    with pytest.raises(DuplicateActionError):
        database.record_action(action(second, amount=1799 if second == ActionType.REFUND else 0))
    assert len(database.list_actions(order_id="SS-1042")) == 1


def test_simultaneous_refunds_pay_out_once(database):
    def attempt(_):
        try:
            database.record_action(action(ActionType.REFUND, amount=1799))
            return "paid"
        except DuplicateActionError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))
    assert results.count("paid") == 1
    assert database.total_returned_inr("SS-1042") == 1799


def test_different_items_in_one_order_can_each_be_refunded(database):
    database.record_action(action(ActionType.REFUND, "SS-1056", "HM-LMP-01", 3598))
    database.record_action(action(ActionType.REFUND, "SS-1056", "EL-BUD-01", 2499))
    assert database.total_returned_inr("SS-1056") == 6097


def test_earlier_refund_is_seeded(database):
    assert database.total_returned_inr("SS-1055") == 3499


def test_cancellation_updates_the_order_and_cannot_repeat(database):
    cancel = action(ActionType.CANCELLATION, "SS-1048", None, 1599)
    database.record_action(cancel)
    assert database.get_order("SS-1048").status == OrderStatus.CANCELLED
    with pytest.raises(InvalidActionError):
        database.record_action(cancel)
    assert database.total_returned_inr("SS-1048") == 1599


def test_dispatched_order_cannot_be_cancelled(database):
    with pytest.raises(InvalidActionError):
        database.record_action(action(ActionType.CANCELLATION, "SS-1049", None))
    assert database.get_order("SS-1049").status == OrderStatus.SHIPPED
    assert database.list_actions(order_id="SS-1049") == []


@pytest.mark.parametrize("order_id, sku", [("SS-9999", "HM-LMP-01"), ("SS-1042", "EL-BUD-01")])
def test_action_on_missing_order_or_item_is_rejected(database, order_id, sku):
    with pytest.raises(InvalidActionError):
        database.record_action(action(ActionType.REFUND, order_id, sku, 100))


def test_escalation_waits_for_review(database):
    record = database.record_action(action(ActionType.ESCALATION, None, None))
    assert record.status == ActionStatus.PENDING_REVIEW


def test_reset_restores_the_original_data(database):
    database.record_action(action(ActionType.CANCELLATION, "SS-1048", None))
    database.reset(load_orders(), load_prior_actions())
    assert database.get_order("SS-1048").status == OrderStatus.PROCESSING
    assert len(database.list_actions()) == 1


def test_missing_database_gives_setup_instructions(tmp_path):
    with pytest.raises(DatabaseError, match="app.database --reset"):
        Database(tmp_path / "empty.db").get_order("SS-1042")
    with pytest.raises(DatabaseError, match="Cannot open"):
        Database(tmp_path / "no" / "folder.db").get_order("SS-1042")
