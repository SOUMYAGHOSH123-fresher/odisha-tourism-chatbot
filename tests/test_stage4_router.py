"""
Stage 4 Unit Tests: Hybrid Router, /api/chat Routing & HITL Booking Endpoints.
"""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.agents.router import _extract_trip_params, classify_query_route
from src.api import app


class TestStage4RouterAndHITL(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_extract_trip_params_with_external_origin_and_budget(self):
        q = "Plan a 2 day trip to Puri from Kolkata for 2 adults under 15000"
        params = _extract_trip_params(q)
        self.assertEqual(params["origin"], "Kolkata")
        self.assertFalse(params["origin_assumed"])
        self.assertEqual(params["destination"], "Puri")
        self.assertEqual(params["days"], 2)
        self.assertEqual(params["nights"], 1)
        self.assertEqual(params["travelers"], 2)
        self.assertEqual(params["max_budget_inr"], 15000)

        decision = classify_query_route(q)
        self.assertEqual(decision["route"], "trip_plan")

    def test_statewide_odisha_trip_routes_to_graphflow(self):
        q = "plan for 3 day's trip in teh odihsa"
        decision = classify_query_route(q)
        self.assertEqual(decision["route"], "trip_plan")
        self.assertEqual(decision["params"]["destination"], "Puri")
        self.assertTrue(decision["params"]["destination_assumed"])
        self.assertTrue(decision["params"]["origin_assumed"])
        self.assertEqual(decision["params"]["days"], 3)
        self.assertEqual(decision["params"]["nights"], 2)

        q4 = "would plan for a 4 days trip to odisha"
        p4 = _extract_trip_params(q4)
        self.assertEqual(p4["days"], 4)
        self.assertEqual(p4["nights"], 3)

        q_both = "4 days 3 nights trip to Puri"
        pb = _extract_trip_params(q_both)
        self.assertEqual(pb["days"], 4)
        self.assertEqual(pb["nights"], 3)

        q_nights = "2 nights trip to Konark"
        pn = _extract_trip_params(q_nights)
        self.assertEqual(pn["days"], 3)
        self.assertEqual(pn["nights"], 2)

    def test_followup_booking_query_inherits_odisha_dest_from_history(self):
        history = [
            {"role": "user", "content": "plan for 3 day's trip in odisha"},
            {"role": "assistant", "content": "Day 1: Visit Bhubaneswar, Konark, and Puri."},
        ]
        q = "suggest me the ticket, flight booking within a budget"
        decision = classify_query_route(q, chat_history=history)
        self.assertEqual(decision["route"], "trip_plan")
        self.assertIsNotNone(decision["params"]["destination"])

    def test_router_routes_info_to_rag_and_non_odisha_to_decline(self):
        self.assertEqual(classify_query_route("Tell me about Konark Sun Temple")["route"], "rag_qa")
        self.assertEqual(classify_query_route("Plan a trip to Goa for 3 days")["route"], "out_of_scope")

        resp = self.client.post("/api/chat", json={"query": "Plan a trip to Goa for 3 days"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["agent_mode"], "scope_gate_decline")
        self.assertEqual(data["sources"], [])

    def test_chat_falls_back_to_rag_if_graphflow_errors(self):
        mock_rag = {
            "query": "Plan a 2 day trip to Puri from Kolkata",
            "answer": "Puri travel guide fallback.",
            "sources": [],
            "budget": {"total_retained": 0, "packed_count": 0, "omitted_count": 0, "total_chars": 0, "budget_cap": 4000, "budget_hit": False},
            "dynamic_place": "Puri",
            "weather": None,
        }
        with patch("src.agents.router.run_planning_travel_workflow", side_effect=RuntimeError("LLM offline")), \
             patch("src.agents.router.ask_chatbot", return_value=mock_rag):
            resp = self.client.post("/api/chat", json={"query": "Plan a 2 day trip to Puri from Kolkata"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["agent_mode"], "rag_direct")
        self.assertTrue(resp.json()["graphflow_fallback"])
        self.assertIn("LLM offline", resp.json()["fallback_reason"])
        self.assertEqual(resp.json()["answer"], "Puri travel guide fallback.")

    def test_hitl_booking_prepare_and_confirm_flow(self):
        # Reject non-Odisha destination
        bad_dest = self.client.post("/api/bookings/prepare", json={
            "booking_type": "hotel",
            "provider_name": "Goa Resort",
            "item_summary": "2 nights",
            "destination": "Goa",
            "total_inr": 5000,
        })
        self.assertEqual(bad_dest.status_code, 400)

        # Valid prepare
        prep = self.client.post("/api/bookings/prepare", json={
            "booking_type": "hotel",
            "provider_name": "OTDC Panthanivas Puri",
            "item_summary": "2 nights Deluxe AC Room",
            "destination": "Puri",
            "travelers": 2,
            "total_inr": 5700,
            "currency": "INR",
            "is_estimated": True,
        })
        self.assertEqual(prep.status_code, 200)
        conf_id = prep.json()["confirmation_id"]
        self.assertTrue(prep.json()["requires_user_confirmation"])

        # Reject unauthenticated confirm -> 401
        unauth = self.client.post("/api/bookings/confirm", json={
            "confirmation_id": conf_id,
            "user_confirmed": True,
        })
        self.assertEqual(unauth.status_code, 401)

        # Register/login user for booking confirmation
        import uuid
        self.client.post("/api/auth/register", json={
            "email": f"booker_{uuid.uuid4().hex[:6]}@example.com",
            "name": "Test Booker",
            "password": "password123",
        })

        # Reject without explicit user_confirmed=True
        unconfirmed = self.client.post("/api/bookings/confirm", json={
            "confirmation_id": conf_id,
            "user_confirmed": False,
        })
        self.assertEqual(unconfirmed.status_code, 400)

        # Confirm once
        confirmed = self.client.post("/api/bookings/confirm", json={
            "confirmation_id": conf_id,
            "user_confirmed": True,
        })
        self.assertEqual(confirmed.status_code, 200)
        self.assertEqual(confirmed.json()["status"], "confirmed")
        self.assertIsNotNone(confirmed.json()["user_id"])

        # Token is single-use
        replay = self.client.post("/api/bookings/confirm", json={
            "confirmation_id": conf_id,
            "user_confirmed": True,
        })
        self.assertEqual(replay.status_code, 404)
        self.client.post("/api/auth/logout")

    def test_hitl_booking_rejects_expired_token_and_invalid_currency_or_amount(self):
        from datetime import datetime, timedelta, timezone
        from src.db import _connect, _DB_LOCK, _ph

        # Non-INR currency rejected
        bad_curr = self.client.post("/api/bookings/prepare", json={
            "booking_type": "hotel",
            "provider_name": "OTDC Panthanivas Puri",
            "item_summary": "1 night",
            "destination": "Puri",
            "total_inr": 2000,
            "currency": "USD",
        })
        self.assertEqual(bad_curr.status_code, 400)

        # Zero/negative amount rejected
        bad_amt = self.client.post("/api/bookings/prepare", json={
            "booking_type": "train",
            "provider_name": "Vande Bharat (#20835)",
            "item_summary": "AC Chair Car (CC)",
            "origin": "HWH",
            "destination": "Puri",
            "total_inr": 0,
        })
        self.assertEqual(bad_amt.status_code, 400)

        # Train prepare + expired token -> 410 Gone
        prep_train = self.client.post("/api/bookings/prepare", json={
            "booking_type": "train",
            "provider_name": "Vande Bharat (#20835)",
            "item_summary": "AC Chair Car (CC)",
            "origin": "HWH",
            "destination": "Puri",
            "total_inr": 950,
            "currency": "INR",
            "is_estimated": True,
        })
        self.assertEqual(prep_train.status_code, 200)
        train_conf_id = prep_train.json()["confirmation_id"]

        past_iso = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        with _DB_LOCK:
            backend, conn = _connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    f"UPDATE bookings SET expires_at = {_ph(backend, 1)} WHERE confirmation_id = {_ph(backend, 1)}",
                    (past_iso, train_conf_id),
                )
                if backend == "sqlite":
                    conn.commit()
            finally:
                conn.close()

        import uuid
        self.client.post("/api/auth/register", json={
            "email": f"exp_{uuid.uuid4().hex[:6]}@example.com",
            "name": "Expired Tester",
            "password": "password123",
        })
        expired_resp = self.client.post("/api/bookings/confirm", json={
            "confirmation_id": train_conf_id,
            "user_confirmed": True,
        })
        self.assertEqual(expired_resp.status_code, 410)
        self.client.post("/api/auth/logout")

    def test_booking_prepare_date_and_traveler_bounds_and_chat_bounds(self):
        from datetime import date, timedelta
        yesterday = (date.today() - timedelta(days=1)).isoformat()

        past_date_resp = self.client.post("/api/bookings/prepare", json={
            "booking_type": "hotel",
            "provider_name": "OTDC Panthanivas Puri",
            "item_summary": "1 night",
            "destination": "Puri",
            "check_in": yesterday,
            "total_inr": 2000,
        })
        self.assertEqual(past_date_resp.status_code, 422)

        zero_travelers = self.client.post("/api/bookings/prepare", json={
            "booking_type": "hotel",
            "provider_name": "OTDC Panthanivas Puri",
            "item_summary": "1 night",
            "destination": "Puri",
            "travelers": 0,
            "total_inr": 2000,
        })
        self.assertEqual(zero_travelers.status_code, 422)

        bad_chat = self.client.post("/api/chat", json={"query": "Puri", "top_k": 100})
        self.assertEqual(bad_chat.status_code, 422)

    def test_chat_returns_clear_messages_for_groq_failures(self):
        with patch("src.api.route_chat_request", side_effect=RuntimeError("Error code: 429 - Rate limit reached")):
            r429 = self.client.post("/api/chat", json={"query": "Tell me about Puri"})
        self.assertEqual(r429.status_code, 429)
        self.assertIn("rate limit", r429.json()["message"].lower())

        with patch("src.api.route_chat_request", side_effect=RuntimeError("Error code: 401 - Invalid API key")):
            r401 = self.client.post("/api/chat", json={"query": "Tell me about Puri"})
        self.assertEqual(r401.status_code, 401)
        self.assertIn("api key", r401.json()["message"].lower())

        with patch("src.api.route_chat_request", side_effect=RuntimeError("Request timeout while connecting")):
            r503 = self.client.post("/api/chat", json={"query": "Tell me about Puri"})
        self.assertEqual(r503.status_code, 503)
        self.assertIn("network or timeout", r503.json()["message"].lower())

    def test_chat_graphflow_returns_trip_summary_and_inline_hitl_options(self):
        mock_gf = {
            "answer": "### Day 1: Bhubaneswar to Puri\n- Morning: Travel to Puri.",
            "sources": [],
            "weather": None,
            "places": [],
            "budget_evaluation": {
                "verified_total_inr": 0,
                "estimated_total_inr": 5760,
                "combined_total_inr": 5760,
                "max_budget_inr": None,
                "currency": "INR",
                "budget_status": "no_budget_cap",
            },
            "validated_data": {
                "hotels": {
                    "hotels": [{
                        "hotel_name": "OTDC Panthanivas Puri",
                        "direct_booking_url": "https://www.bookodisha.com/",
                        "rooms": [{"room_type": "Deluxe AC Room", "price_numeric": 2850, "is_estimated": True, "cancellation_policy": "Free cancellation"}],
                    }]
                },
                "trains": {
                    "trains": [{
                        "train_name": "Vande Bharat Express",
                        "train_number": "20835",
                        "origin_station_code": "BBS",
                        "destination_station_name": "Puri",
                        "direct_booking_url": "https://www.confirmtkt.com/",
                        "irctc_url": "https://www.irctc.co.in/nget/train-search",
                        "classes": [{"class_name": "AC Chair Car", "travel_class": "CC", "fare_numeric": 60, "is_estimated": True}],
                    }]
                },
            },
        }
        with patch("src.agents.router.run_planning_travel_workflow", return_value=mock_gf):
            resp = self.client.post("/api/chat", json={"query": "would plan for a 3 days trip to odisha"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["agent_mode"], "graphflow")
        self.assertEqual(data["trip_summary"]["days"], 3)
        self.assertEqual(data["trip_summary"]["nights"], 2)
        self.assertTrue(data["trip_summary"]["origin_assumed"])
        self.assertTrue(data["trip_summary"]["destination_assumed"])
        self.assertEqual(len(data["hitl_options"]), 2)
        # Hotel cost is 2 nights * 2850 = 5700
        hotel_opt = next(o for o in data["hitl_options"] if o["booking_type"] == "hotel")
        self.assertEqual(hotel_opt["total_inr"], 5700)
        self.assertIn("google.com/travel/search", hotel_opt["deep_link_url"])
        train_opt = next(o for o in data["hitl_options"] if o["booking_type"] == "train")
        self.assertIn("ixigo.com/trains/trains-list", train_opt["deep_link_url"])
        # Sources by category, cost breakdown, and validation notes are populated
        self.assertIn("Accommodation", data["sources_by_category"])
        self.assertIn("Intercity Travel", data["sources_by_category"])
        acc_card = next(c for c in data["cost_breakdown"] if c["category"] == "Accommodation")
        self.assertEqual(acc_card["amount_label"], "~₹5,700")
        transit_card = next(c for c in data["cost_breakdown"] if c["category"] == "Intercity Travel")
        self.assertEqual(transit_card["amount_label"], "~₹60")
        self.assertGreater(len(data["validation_notes"]), 0)

    def test_auth_session_persistence_and_metrics(self):
        import uuid
        email = f"traveler_{uuid.uuid4().hex[:6]}@example.com"

        reg = self.client.post("/api/auth/register", json={
            "email": email,
            "name": "Odisha Explorer",
            "password": "password123",
        })
        self.assertEqual(reg.status_code, 200)
        self.assertIn("odisha_session", reg.cookies)

        me = self.client.get("/api/auth/me")
        self.assertEqual(me.status_code, 200)
        self.assertTrue(me.json()["authenticated"])
        self.assertEqual(me.json()["user"]["email"], email)

        logout = self.client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 200)

        me_after = self.client.get("/api/auth/me")
        self.assertFalse(me_after.json()["authenticated"])

        bookings = self.client.get("/api/bookings")
        self.assertEqual(bookings.status_code, 200)
        self.assertIn("bookings", bookings.json())

        metrics = self.client.get("/api/metrics")
        self.assertEqual(metrics.status_code, 401)

    def test_rbac_user_vs_admin_access_control(self):
        import os
        import uuid

        # 1. Guest: blocked on admin endpoints, /api/stats redacted
        self.assertEqual(self.client.get("/api/metrics").status_code, 401)
        self.assertEqual(self.client.post("/api/inspect", json={"query": "Puri"}).status_code, 401)
        self.assertTrue(self.client.get("/api/stats").json().get("restricted"))
        self.assertNotIn("documents", self.client.get("/api/stats").json())

        # 2. Normal user: 403 on admin endpoints, /api/stats still redacted
        user_email = f"user_{uuid.uuid4().hex[:6]}@example.com"
        r_user = self.client.post("/api/auth/register", json={
            "email": user_email,
            "name": "Normal User",
            "password": "password123",
        })
        self.assertEqual(r_user.status_code, 200)
        self.assertEqual(r_user.json()["user"]["role"], "user")
        self.assertEqual(self.client.get("/api/metrics").status_code, 403)
        self.assertEqual(self.client.post("/api/inspect", json={"query": "Puri"}).status_code, 403)
        self.assertEqual(self.client.post("/api/dry-run", files={"file": ("a.pdf", b"%PDF", "application/pdf")}).status_code, 403)
        self.assertEqual(self.client.post("/api/commit-pdf", files={"file": ("a.pdf", b"%PDF", "application/pdf")}).status_code, 403)
        self.assertTrue(self.client.get("/api/stats").json().get("restricted"))
        self.client.post("/api/auth/logout")

        # 3. Admin/Superuser via ADMIN_EMAILS: allowed full access
        admin_email = f"admin_{uuid.uuid4().hex[:6]}@example.com"
        with patch.dict(os.environ, {"ADMIN_EMAILS": admin_email}, clear=False):
            r_admin = self.client.post("/api/auth/register", json={
                "email": admin_email,
                "name": "Super Admin",
                "password": "password123",
            })
            self.assertEqual(r_admin.status_code, 200)
            self.assertEqual(r_admin.json()["user"]["role"], "admin")
            self.assertEqual(self.client.get("/api/metrics").status_code, 200)
            stats_admin = self.client.get("/api/stats").json()
            self.assertFalse(stats_admin.get("restricted", False))
            self.assertIn("total_chunks", stats_admin)
            self.client.post("/api/auth/logout")

    def test_history_query_hides_booking_cards_and_suggests_unique_topic_followups(self):
        import asyncio
        from src.agents.router import build_follow_up_suggestions, route_chat_request

        # "Best hotels and stays in Cuttack" now routes to trip_plan
        hotel_decision = classify_query_route("Best hotels and stays in Cuttack")
        self.assertEqual(hotel_decision["route"], "trip_plan")
        self.assertEqual(hotel_decision["params"]["destination"], "Cuttack")

        # Never repeats the exact question the user just asked
        hotel_sugg = build_follow_up_suggestions(
            "Best hotels and stays in Cuttack",
            "graphflow",
            destination="Cuttack",
            origin="Bhubaneswar",
        )
        self.assertNotIn("Best hotels and stays in Cuttack", hotel_sugg)

        # History query gets history-focused suggestions, no hotel/train cards
        barbati_sugg = build_follow_up_suggestions(
            "What happened to Barbati Fort at Cuttack?",
            "rag_direct",
            destination="Cuttack",
        )
        self.assertTrue(any("Barabati" in s or "Cuttack" in s or "Kalinga" in s for s in barbati_sugg))
        self.assertFalse(any("hotels" in s.lower() for s in barbati_sugg))

        mock_rag = {
            "query": "What happened to Barbati Fort at Cuttack?",
            "answer": "British forces captured Barbati Fort on 14 October 1803.",
            "sources": [],
            "budget": {"total_retained": 0, "packed_count": 0, "omitted_count": 0, "total_chars": 0, "budget_cap": 4000, "budget_hit": False},
            "dynamic_place": None,
            "weather": None,
        }
        with patch("src.agents.router.retrieve_relevant_chunks", return_value=[]), \
             patch("src.agents.router.tool_tavily_search", return_value={"status": "unconfigured", "results": []}), \
             patch("src.agents.router.ask_chatbot", return_value=mock_rag):
            res = asyncio.run(route_chat_request("What happened to Barbati Fort at Cuttack?"))
        self.assertEqual(res["places"], [])
        self.assertFalse(any("hotels" in s.lower() for s in res["follow_up_suggestions"]))

    def test_concurrency_isolation_cache_and_follow_up_suggestions(self):
        import asyncio
        from src.agents.router import (
            build_follow_up_suggestions,
            clear_itinerary_cache,
            route_chat_request,
        )

        clear_itinerary_cache()
        call_count = {"n": 0}

        async def fake_workflow(req, user_query=None, model_client=None, nights=None, days=None):
            call_count["n"] += 1
            await asyncio.sleep(0.02)
            return {
                "answer": f"Itinerary for {req.destination} ({days}d/{nights}n)",
                "sources": [],
                "weather": None,
                "places": [],
                "budget_evaluation": {
                    "verified_total_inr": 0,
                    "estimated_total_inr": 2000,
                    "combined_total_inr": 2000,
                    "max_budget_inr": req.max_budget_inr,
                    "currency": "INR",
                    "budget_status": "no_budget_cap",
                },
                "validated_data": {},
            }

        dests = ["Puri", "Konark", "Bhubaneswar", "Sambalpur"] * 3
        with patch("src.agents.router.run_planning_travel_workflow", side_effect=fake_workflow):
            async def run_all():
                return await asyncio.gather(*[
                    route_chat_request(f"Plan a 2 days trip to {d} from Kolkata")
                    for d in dests
                ])
            results = asyncio.run(run_all())

        # Every concurrent user receives strictly their own destination (zero mix-up)
        for d, res in zip(dests, results):
            self.assertEqual(res["agent_mode"], "graphflow")
            self.assertEqual(res["trip_summary"]["destination"], d)
            self.assertIn(d, res["answer"])
            self.assertGreater(len(res["follow_up_suggestions"]), 0)

        # Identical repeat request hits TTL cache without re-running workflow
        before_calls = call_count["n"]
        with patch("src.agents.router.run_planning_travel_workflow", side_effect=fake_workflow):
            cached = asyncio.run(route_chat_request("Plan a 2 days trip to Puri from Kolkata"))
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(call_count["n"], before_calls)

        # Zero-token suggestions tailored per mode
        oos_sugg = build_follow_up_suggestions("Plan trip to Goa", "scope_gate_decline")
        self.assertTrue(any("Puri" in s for s in oos_sugg))
        rag_sugg = build_follow_up_suggestions("Tell me about Puri", "rag_direct", destination="Puri")
        self.assertTrue(any("Puri" in s for s in rag_sugg))
        clear_itinerary_cache()


if __name__ == "__main__":
    unittest.main()
