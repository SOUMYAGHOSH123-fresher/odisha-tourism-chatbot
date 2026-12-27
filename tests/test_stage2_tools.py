"""
Stage 2 Unit Tests: Typed Tool Wrappers, Flight Adapter & Tavily Fallback.
"""

import os
import unittest
from unittest.mock import patch

from src.schemas import RequestBudget
from src.tools import (
    tool_retrieve_rag_context,
    tool_search_hotels,
    tool_search_trains,
    tool_search_places,
    tool_get_weather,
    tool_search_flights,
    tool_tavily_search,
)
from src.validators import is_url_allowed


class TestStage2Tools(unittest.TestCase):
    def test_rag_tool_returns_grounded_chunks(self):
        from src.retrieve import get_retriever

        retriever = get_retriever()
        sample_vec = retriever.embeddings[0]
        budget = RequestBudget(max_tool_calls=5)
        with patch("src.retrieve.get_embedding", return_value=sample_vec):
            res = tool_retrieve_rag_context("Konark Sun Temple", budget=budget, top_k=3)
        self.assertGreater(res["retained_count"], 0)
        self.assertGreater(res["top_score"], 0.35)
        self.assertTrue(len(res["context"]) > 0)
        self.assertEqual(budget.tool_calls_used, 1)

    def test_hotel_tool_scope_and_budget_filter(self):
        budget = RequestBudget(max_tool_calls=5)
        with self.assertRaises(ValueError):
            tool_search_hotels("Goa", budget=budget)

        res = tool_search_hotels("Puri", budget=budget, max_budget_inr=3000)
        self.assertGreater(res["total_hotels"], 0)
        for hotel in res["hotels"]:
            self.assertTrue(is_url_allowed(hotel["direct_booking_url"]))
            for room in hotel["rooms"]:
                self.assertLessEqual(room["price_numeric"], 3000)
                self.assertEqual(room["currency"], "INR")

    def test_train_tool_budget_filter(self):
        budget = RequestBudget(max_tool_calls=5)
        res = tool_search_trains("PURI", origin_city="BBS", budget=budget, max_budget_inr=200)
        self.assertGreater(res["total_trains"], 0)
        for train in res["trains"]:
            for cls in train["classes"]:
                self.assertLessEqual(cls["fare_numeric"], 200)
                self.assertEqual(cls["currency"], "INR")

    def test_flight_tool_external_origin_to_odisha(self):
        budget = RequestBudget(max_tool_calls=5)
        res = tool_search_flights("Delhi", "Puri", budget=budget, max_budget_inr=6000)
        self.assertEqual(res["origin_code"], "DEL")
        self.assertEqual(res["destination_code"], "BBI")
        self.assertGreater(res["total_flights"], 0)
        for fl in res["flights"]:
            self.assertLessEqual(fl["price_numeric"], 6000)
            self.assertTrue(fl["is_estimated"])
            self.assertTrue(is_url_allowed(fl["direct_booking_url"]))

        with self.assertRaises(ValueError):
            tool_search_flights("Delhi", "Manali", budget=budget)

    def test_places_and_weather_tools(self):
        budget = RequestBudget(max_tool_calls=5)
        places = tool_search_places("Distance to Puri", budget=budget)
        self.assertGreater(len(places), 0)
        self.assertEqual(places[0]["id"], "puri")

        with patch("src.weather.fetch_live_weather", return_value=None):
            w = tool_get_weather("weather in Puri", budget=budget)
            self.assertIsNotNone(w["context"])

    def test_tavily_budget_cap_and_unconfigured_graceful(self):
        budget = RequestBudget(max_tool_calls=5, max_tavily_calls=1)
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
            res = tool_tavily_search("Ratha Yatra 2026 dates", budget=budget)
            self.assertEqual(res["status"], "unconfigured")
            self.assertEqual(res["results"], [])

        # Second call must be blocked by per-request Tavily cap
        with self.assertRaises(RuntimeError):
            tool_tavily_search("Another search", budget=budget)


if __name__ == "__main__":
    unittest.main()
