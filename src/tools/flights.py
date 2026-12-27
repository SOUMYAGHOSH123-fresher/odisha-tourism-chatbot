"""
Flight Search Tool Adapter for Odisha Tourism Multi-Agent System.

Resolves Odisha airports (BBI, JRG, JPY, RRK) and major Indian origin hubs,
returns validated FlightRecommendation payloads with explicit is_estimated=True
flags, INR currency normalization, and allowlisted booking links.
"""

from typing import Any, Dict, List, Optional

from src.schemas import FlightRecommendation, RequestBudget
from src.validators import filter_by_budget, is_odisha_destination, is_url_allowed

ODISHA_AIRPORTS = {
    "bhubaneswar": "BBI",
    "bbsr": "BBI",
    "bbs": "BBI",
    "puri": "BBI",
    "konark": "BBI",
    "chilika": "BBI",
    "cuttack": "BBI",
    "jharsuguda": "JRG",
    "sambalpur": "JRG",
    "hirakud": "JRG",
    "jeypore": "JPY",
    "koraput": "JPY",
    "rourkela": "RRK",
}

ORIGIN_AIRPORTS = {
    "delhi": ("DEL", 5200, "2h 15m"),
    "new delhi": ("DEL", 5200, "2h 15m"),
    "kolkata": ("CCU", 3400, "1h 10m"),
    "calcutta": ("CCU", 3400, "1h 10m"),
    "mumbai": ("BOM", 5800, "2h 20m"),
    "bengaluru": ("BLR", 5400, "2h 05m"),
    "bangalore": ("BLR", 5400, "2h 05m"),
    "hyderabad": ("HYD", 4300, "1h 35m"),
    "chennai": ("MAA", 4600, "1h 50m"),
    "bhubaneswar": ("BBI", 2800, "1h 00m"),
    "rourkela": ("RRK", 2800, "1h 00m"),
}


def _resolve_airport_code(city: str, airport_map: Dict[str, Any], default: str) -> str:
    clean = (city or "").lower().strip()
    for key, val in airport_map.items():
        if key in clean:
            return val[0] if isinstance(val, tuple) else val
    return default


def tool_search_flights(
    origin_city: str,
    destination_city: str,
    budget: RequestBudget,
    max_budget_inr: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Searches benchmark flight options from any origin into Odisha airports,
    enforcing Odisha destination gate, INR budget cap, and URL allowlist.
    """
    budget.record_tool_call(is_tavily=False)
    if not is_odisha_destination(destination_city):
        raise ValueError(
            f"Flight destination '{destination_city}' is outside Odisha."
        )

    dest_code = _resolve_airport_code(destination_city, ODISHA_AIRPORTS, "BBI")
    orig_clean = (origin_city or "Delhi").lower().strip()
    orig_code, base_fare, duration = ("DEL", 5200, "2h 15m")
    for key, info in ORIGIN_AIRPORTS.items():
        if key in orig_clean:
            orig_code, base_fare, duration = info
            break

    if orig_code == dest_code:
        return {
            "origin_code": orig_code,
            "destination_code": dest_code,
            "total_flights": 0,
            "flights": [],
            "note": f"Origin and destination share airport {dest_code}; use rail or road transit instead.",
        }

    booking_url = f"https://www.skyscanner.co.in/transport/flights/{orig_code.lower()}/{dest_code.lower()}/"
    indigo_url = "https://www.goindigo.in/"

    candidates = [
        FlightRecommendation(
            airline="IndiGo",
            flight_number="6E-2041",
            origin_code=orig_code,
            destination_code=dest_code,
            departure_time="08:30 AM",
            arrival_time="10:45 AM",
            duration=duration,
            price_numeric=base_fare,
            currency="INR",
            is_estimated=True,
            direct_booking_url=indigo_url,
        ),
        FlightRecommendation(
            airline="Air India",
            flight_number="AI-771",
            origin_code=orig_code,
            destination_code=dest_code,
            departure_time="04:15 PM",
            arrival_time="06:30 PM",
            duration=duration,
            price_numeric=base_fare + 950,
            currency="INR",
            is_estimated=True,
            direct_booking_url=booking_url,
        ),
    ]

    valid_flights = [
        f for f in filter_by_budget(
            candidates,
            max_budget_inr=max_budget_inr,
            price_getter=lambda f: f.price_numeric,
            currency_getter=lambda f: f.currency,
        )
        if is_url_allowed(f.direct_booking_url)
    ]

    return {
        "origin_code": orig_code,
        "destination_code": dest_code,
        "total_flights": len(valid_flights),
        "flights": [f.model_dump() for f in valid_flights],
        "note": "Estimated benchmark fares in INR; verify live inventory on the airline/search link before booking.",
    }
