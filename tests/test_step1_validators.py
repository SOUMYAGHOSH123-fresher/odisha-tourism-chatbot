"""
Step 1 Unit Tests: Pydantic Schemas, Deterministic Python Validators & Cache Safety.
"""

from datetime import date, timedelta
import unittest
from pydantic import ValidationError

from src.schemas import (
    RoomOption,
    TrainClassFare,
    TripPlanRequest,
    RequestBudget,
)
from src.validators import (
    is_odisha_destination,
    validate_trip_inputs,
    validate_price_entry,
    filter_by_budget,
    is_url_allowed,
    validate_and_filter_urls,
)
from src.hotels import get_hotel_recommendations
from src.trains import get_train_recommendations


class TestStep1Schemas(unittest.TestCase):
    def test_room_option_defaults_and_positive_price(self):
        room = RoomOption(
            room_type="Standard AC",
            price_per_night="₹1,650/night",
            price_numeric=1650,
            occupancy="2 Adults",
        )
        self.assertEqual(room.currency, "INR")
        self.assertTrue(room.is_estimated)

        with self.assertRaises(ValidationError):
            RoomOption(
                room_type="Invalid",
                price_per_night="₹0/night",
                price_numeric=0,
                occupancy="2 Adults",
            )

    def test_train_class_fare_positive_price(self):
        with self.assertRaises(ValidationError):
            TrainClassFare(
                travel_class="CC",
                class_name="AC Chair Car",
                fare_estimate="₹-100",
                fare_numeric=-100,
            )

    def test_trip_plan_request_date_validation(self):
        tomorrow = date.today() + timedelta(days=1)
        day_after = date.today() + timedelta(days=3)
        yesterday = date.today() - timedelta(days=1)

        valid = TripPlanRequest(
            origin="Delhi",
            destination="Puri",
            check_in=tomorrow,
            check_out=day_after,
            travelers=2,
            max_budget_inr=15000,
        )
        self.assertEqual(valid.destination, "Puri")

        with self.assertRaises(ValidationError):
            TripPlanRequest(origin="Delhi", destination="Puri", check_in=yesterday)

        with self.assertRaises(ValidationError):
            TripPlanRequest(
                origin="Delhi",
                destination="Puri",
                check_in=day_after,
                check_out=tomorrow,
            )

    def test_request_budget_isolation(self):
        b1 = RequestBudget(max_tool_calls=2, max_tavily_calls=1)
        b2 = RequestBudget(max_tool_calls=2, max_tavily_calls=1)
        b1.record_tool_call(is_tavily=True)
        with self.assertRaises(RuntimeError):
            b1.record_tool_call(is_tavily=True)
        # b2 remains isolated
        self.assertTrue(b2.can_call_tavily())


class TestStep1Validators(unittest.TestCase):
    def test_odisha_scope_gate(self):
        self.assertTrue(is_odisha_destination("Puri"))
        self.assertTrue(is_odisha_destination("Rourkela"))
        self.assertTrue(is_odisha_destination("Bhubaneswar"))
        self.assertTrue(is_odisha_destination("Konark Sun Temple"))
        self.assertFalse(is_odisha_destination("Goa"))
        self.assertFalse(is_odisha_destination("Manali"))

        # External origin -> Odisha destination is ALLOWED
        req_ok = TripPlanRequest(origin="New Delhi", destination="Puri")
        self.assertEqual(validate_trip_inputs(req_ok).destination, "Puri")

        # Non-Odisha destination is REJECTED
        req_bad = TripPlanRequest(origin="Bhubaneswar", destination="Goa")
        with self.assertRaises(ValueError):
            validate_trip_inputs(req_bad)

    def test_price_and_budget_filter(self):
        self.assertEqual(validate_price_entry(1500, "INR"), 1500)
        with self.assertRaises(ValueError):
            validate_price_entry(1500, "USD")
        with self.assertRaises(ValueError):
            validate_price_entry(0, "INR")

        items = [{"name": "Budget", "price": 1200}, {"name": "Luxury", "price": 6800}]
        filtered = filter_by_budget(items, max_budget_inr=2000, price_getter=lambda x: x["price"])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["name"], "Budget")

    def test_url_allowlist(self):
        self.assertTrue(is_url_allowed("https://www.irctc.co.in/nget/train-search"))
        self.assertTrue(is_url_allowed("https://www.bookodisha.com/"))
        self.assertFalse(is_url_allowed("http://www.irctc.co.in/nget/train-search"))
        self.assertFalse(is_url_allowed("https://irctc.co.in.evil.com/phish"))
        self.assertFalse(is_url_allowed("https://unknown-site.example.org/book"))

        urls = [
            "https://www.confirmtkt.com/train-running-status/20835",
            "https://evil.example.com/fake",
        ]
        self.assertEqual(
            validate_and_filter_urls(urls),
            ["https://www.confirmtkt.com/train-running-status/20835"],
        )

    def test_existing_engines_remain_valid(self):
        hotels = get_hotel_recommendations("Puri")
        self.assertGreater(hotels.total_hotels, 0)
        self.assertTrue(all(r.currency == "INR" and r.price_numeric > 0 for h in hotels.hotels for r in h.rooms))

        trains = get_train_recommendations("PURI", origin_city="BBS")
        self.assertGreater(trains.total_trains, 0)
        self.assertTrue(all(c.currency == "INR" and c.fare_numeric > 0 for t in trains.trains for c in t.classes))

        # Verify all generated URLs pass the allowlist gate
        for h in hotels.hotels:
            self.assertTrue(is_url_allowed(h.direct_booking_url), f"Disallowed hotel URL: {h.direct_booking_url}")
        for t in trains.trains:
            self.assertTrue(is_url_allowed(t.direct_booking_url), f"Disallowed train URL: {t.direct_booking_url}")
            self.assertTrue(is_url_allowed(t.irctc_url), f"Disallowed IRCTC URL: {t.irctc_url}")

    def test_trip_plan_extra_edge_cases(self):
        tomorrow = date.today() + timedelta(days=1)
        too_long = tomorrow + timedelta(days=31)

        # check_out without check_in
        with self.assertRaises(ValidationError):
            TripPlanRequest(origin="Delhi", destination="Puri", check_out=tomorrow)

        # stay > 30 nights
        with self.assertRaises(ValidationError):
            TripPlanRequest(origin="Delhi", destination="Puri", check_in=tomorrow, check_out=too_long)

        # travelers out of range
        with self.assertRaises(ValidationError):
            TripPlanRequest(origin="Delhi", destination="Puri", travelers=0)

    def test_offline_resolve_place_does_not_poison_cache(self):
        from unittest.mock import patch
        from src.places import resolve_place, _load_discovered_places

        unique_place = "NonExistentTestPlaceXYZ999"
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            res = resolve_place(unique_place)
            self.assertIsNotNone(res)
            self.assertEqual(res["name"], unique_place.title())

        cached = _load_discovered_places(force_reload=True)
        self.assertNotIn("nonexistenttestplacexyz999", cached)

    def test_fastapi_endpoints_return_validated_payloads(self):
        from fastapi.testclient import TestClient
        from src.api import app

        client = TestClient(app)
        h_resp = client.get("/api/recommendations/hotels?destination=Puri")
        self.assertEqual(h_resp.status_code, 200)
        h_data = h_resp.json()
        self.assertGreater(h_data["total_hotels"], 0)
        self.assertEqual(h_data["hotels"][0]["rooms"][0]["currency"], "INR")

        t_resp = client.get("/api/recommendations/trains?destination_code=PURI&origin_city=BBS")
        self.assertEqual(t_resp.status_code, 200)
        t_data = t_resp.json()
        self.assertGreater(t_data["total_trains"], 0)
        self.assertEqual(t_data["trains"][0]["classes"][0]["currency"], "INR")


if __name__ == "__main__":
    unittest.main()
