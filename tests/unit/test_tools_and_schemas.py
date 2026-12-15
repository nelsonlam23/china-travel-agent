# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests verifying tool schemas, docstrings, guided errors, persistence, and HITL."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.persistence.store import TravelDataStore, set_travel_store_for_tests
from app.tools import (
    book_china_flight_reservation,
    book_china_flight_reservation_tool,
    book_china_restaurant_table,
    book_china_restaurant_table_tool,
    book_high_speed_rail_ticket,
    book_high_speed_rail_ticket_tool,
    cancel_travel_reservation,
    cancel_travel_reservation_tool,
    get_traveler_booking_summary,
    get_traveler_booking_summary_tool,
    lookup_china_travel_knowledge,
    lookup_china_travel_knowledge_tool,
    reserve_china_hotel_stay,
    reserve_china_hotel_stay_tool,
    search_china_flights,
    search_china_flights_tool,
    search_china_hotels,
    search_china_hotels_tool,
    search_china_restaurants,
    search_china_restaurants_tool,
    search_high_speed_rail_routes,
    search_high_speed_rail_routes_tool,
)


def _mock_tool_context(user_id: str = "traveler_1", session_id: str = "sess_1"):
    return SimpleNamespace(
        session=SimpleNamespace(user_id=user_id, id=session_id),
        state={},
        invocation_id="inv-test-001",
    )


@pytest.fixture(autouse=True)
def isolated_store(tmp_path: Path):
    """Provide an isolated temporary SQLite TravelDataStore per test."""
    store = TravelDataStore(db_path=tmp_path / "test_travel.db")
    set_travel_store_for_tests(store)
    yield store
    set_travel_store_for_tests(None)


def test_all_tools_have_docstrings_and_valid_json_schemas() -> None:
    """Verify every FunctionTool emits a valid schema and human-readable docstring."""
    all_tools = [
        search_china_flights_tool,
        search_high_speed_rail_routes_tool,
        book_china_flight_reservation_tool,
        book_high_speed_rail_ticket_tool,
        search_china_hotels_tool,
        reserve_china_hotel_stay_tool,
        search_china_restaurants_tool,
        book_china_restaurant_table_tool,
        lookup_china_travel_knowledge_tool,
        get_traveler_booking_summary_tool,
        cancel_travel_reservation_tool,
    ]
    for tool in all_tools:
        decl = tool._get_declaration()
        assert decl is not None, f"Declaration missing for {tool.name}"
        assert decl.description and "Args:" in decl.description, (
            f"Tool {tool.name} must include detailed Google-style docstring with Args:"
        )
        schema = decl.parameters_json_schema or {}
        assert schema.get("type") == "object"
        assert "tool_context" not in schema.get("properties", {})


def test_high_stakes_mutating_tools_require_human_confirmation() -> None:
    """Verify all 5 booking/cancellation tools enforce ADK HITL confirmation."""
    hitl_tools = [
        book_china_flight_reservation_tool,
        book_high_speed_rail_ticket_tool,
        reserve_china_hotel_stay_tool,
        book_china_restaurant_table_tool,
        cancel_travel_reservation_tool,
    ]
    for tool in hitl_tools:
        assert tool._require_confirmation is True, (
            f"High-stakes tool {tool.name} must set require_confirmation=True"
        )

    read_only_tools = [
        search_china_flights_tool,
        search_high_speed_rail_routes_tool,
        search_china_hotels_tool,
        search_china_restaurants_tool,
        lookup_china_travel_knowledge_tool,
        get_traveler_booking_summary_tool,
    ]
    for tool in read_only_tools:
        assert tool._require_confirmation is False


def test_search_china_flights_success_and_guided_errors() -> None:
    """Test valid flight search plus guided recovery errors for bad airport/budget."""
    ctx = _mock_tool_context()
    res = search_china_flights("sfo", "pek", "2026-10-12", "economy", 1200.0, ctx)
    assert res["status"] == "success"
    assert res["total_matches"] == 1
    assert res["flights"][0]["flight_id"] == "FLT-SFO-PEK-01"
    assert ctx.state["user:preferred_cabin"] == "economy"

    bad_airport = search_china_flights("XYZ", "PEK", "2026-10-12", "economy", 1200.0)
    assert bad_airport["status"] == "error"
    assert bad_airport["error_code"] == "UNSUPPORTED_ORIGIN_AIRPORT"
    assert bad_airport["recovery_suggestion"]
    assert len(bad_airport["valid_options"]) > 0

    over_budget = search_china_flights("SFO", "PEK", "2026-10-12", "business", 500.0)
    assert over_budget["status"] == "error"
    assert over_budget["error_code"] == "FLIGHTS_EXCEED_BUDGET"
    assert "economy" in over_budget["valid_options"]

    bad_date = search_china_flights("SFO", "PEK", "not-a-date", "economy", 1200.0)
    assert bad_date["status"] == "error"
    assert bad_date["error_code"] == "INVALID_FLIGHT_SEARCH_PARAMS"


def test_search_high_speed_rail_and_hotels_and_dining() -> None:
    """Test CRH rail, foreign-friendly hotels, and dietary-filtered restaurant tools."""
    rail = search_high_speed_rail_routes(
        "Beijing", "Shanghai", "2026-10-16", "second_class"
    )
    assert rail["status"] == "success"
    assert rail["total_matches"] >= 2
    assert rail["trains"][0]["passport_e_ticket_supported"] is True

    bad_rail = search_high_speed_rail_routes(
        "Beijing", "Urumqi", "2026-10-16", "second_class"
    )
    assert bad_rail["status"] == "error"
    assert bad_rail["error_code"] == "NO_DIRECT_RAIL_CORRIDOR"

    hotels = search_china_hotels("Hangzhou", "2026-10-18", "2026-10-21", 250.0, 4, True)
    assert hotels["status"] == "success"
    assert hotels["nights"] == 3
    assert hotels["hotels"][0]["foreign_guest_registration_supported"] is True
    assert hotels["hotels"][0]["total_stay_usd"] == 585.0

    bad_dates = search_china_hotels(
        "Hangzhou", "2026-10-21", "2026-10-18", 250.0, 4, True
    )
    assert bad_dates["status"] == "error"
    assert bad_dates["error_code"] == "INVALID_STAY_DATE_RANGE"

    dining = search_china_restaurants("Chengdu", "Sichuan", "nut_free", 50.0)
    assert dining["status"] == "success"
    assert dining["restaurants"][0]["restaurant_id"] == "RST-CD-001"


def test_end_to_end_booking_persistence_and_ownership_isolation() -> None:
    """Verify bookings persist in SQLite and users cannot cancel other users' trips."""
    ctx_alice = _mock_tool_context(user_id="alice", session_id="s_alice")
    ctx_bob = _mock_tool_context(user_id="bob", session_id="s_bob")

    flt = book_china_flight_reservation(
        "FLT-SFO-PEK-01", "2026-10-12", "Alice Lin", 1, "window", "standard", ctx_alice
    )
    assert flt["status"] == "confirmed"
    assert flt["confirmation_code"].startswith("CNFLT-")

    rail = book_high_speed_rail_ticket(
        "CRH-G1-BJ-SH", "2026-10-16", "Alice Lin", "first_class", 1, "US", ctx_alice
    )
    assert rail["status"] == "confirmed"
    assert rail["confirmation_code"].startswith("CNCRH-")

    hotel = reserve_china_hotel_stay(
        "HTL-HZ-001",
        "2026-10-18",
        "2026-10-21",
        "Alice Lin",
        1,
        1,
        "quiet room",
        ctx_alice,
    )
    assert hotel["status"] == "confirmed"
    assert hotel["total_usd"] == 585.0

    dine = book_china_restaurant_table(
        "RST-CD-001", "2026-10-19", "19:00", 2, "Alice Lin", "nut allergy", ctx_alice
    )
    assert dine["status"] == "confirmed"

    summary = get_traveler_booking_summary(False, ctx_alice)
    assert summary["booking_count"] == 4
    assert summary["total_estimated_usd"] > 0

    # Authorization check: Bob cannot view or cancel Alice's bookings.
    bob_summary = get_traveler_booking_summary(False, ctx_bob)
    assert bob_summary["booking_count"] == 0

    bob_cancel = cancel_travel_reservation(
        flt["confirmation_code"], "unauthorized attempt", ctx_bob
    )
    assert bob_cancel["status"] == "error"
    assert bob_cancel["error_code"] == "RESERVATION_NOT_FOUND"

    # Alice cancels her own flight booking cleanly.
    alice_cancel = cancel_travel_reservation(
        flt["confirmation_code"], "date_change", ctx_alice
    )
    assert alice_cancel["status"] == "cancelled"

    updated = get_traveler_booking_summary(False, ctx_alice)
    assert updated["booking_count"] == 3


def test_persistent_fts5_china_knowledge_lookup() -> None:
    """Verify full-text search against the persistent China Travel Knowledge Base."""
    res = lookup_china_travel_knowledge("Alipay WeChat Pay foreign card", 3)
    assert res["status"] == "success"
    assert any(a["topic"] == "payments" for a in res["articles"])

    visa_res = lookup_china_travel_knowledge("240 hour visa free transit", 2)
    assert visa_res["status"] == "success"
    assert any(a["topic"] == "visa" for a in visa_res["articles"])

    empty = lookup_china_travel_knowledge("   ", 2)
    assert empty["status"] == "error"
    assert empty["error_code"] == "EMPTY_KNOWLEDGE_QUERY"
