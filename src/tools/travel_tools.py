"""
Stage 2 Typed Tool Wrappers for Existing RAG, Hotel, Train, Place & Weather Modules.

Every tool:
1. Enforces per-request RequestBudget isolation (no unbounded loops).
2. Validates inputs & outputs through src/validators.py.
3. Reuses existing src/retrieve.py, src/hotels.py, src/trains.py, src/places.py, src/weather.py.
"""

from typing import Any, Dict, List, Optional

from src.hotels import get_hotel_recommendations
from src.places import detect_places_in_text
from src.retrieve import build_budgeted_context, retrieve_relevant_chunks
from src.schemas import RequestBudget
from src.trains import get_train_recommendations
from src.validators import filter_by_budget, is_odisha_destination, is_url_allowed
from src.weather import get_weather_context


def tool_retrieve_rag_context(
    query: str,
    budget: RequestBudget,
    top_k: int = 5,
    max_context_chars: int = 4000,
) -> Dict[str, Any]:
    """
    Primary RAG knowledge tool wrapping VectorRetriever + build_budgeted_context.
    Returns retained chunk count, top similarity score, budgeted context, and sources.
    """
    budget.record_tool_call(is_tavily=False)
    retained = retrieve_relevant_chunks(query, top_k=top_k)
    context_str, budget_report = build_budgeted_context(
        retained, max_context_chars=max_context_chars
    )
    top_score = max((float(c.get("score", 0.0)) for c in retained), default=0.0)

    return {
        "query": query,
        "retained_count": len(retained),
        "top_score": round(top_score, 3),
        "context": context_str,
        "sources": retained[: budget_report["packed_count"]],
        "budget_report": budget_report,
    }


def tool_search_hotels(
    destination: str,
    budget: RequestBudget,
    max_budget_inr: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Wraps get_hotel_recommendations() with Odisha scope gate, INR budget filter,
    and URL allowlist verification.
    """
    budget.record_tool_call(is_tavily=False)
    if not is_odisha_destination(destination):
        raise ValueError(
            f"Hotel search destination '{destination}' is outside Odisha."
        )

    resp = get_hotel_recommendations(destination)
    filtered_hotels: List[Dict[str, Any]] = []

    for hotel in resp.hotels:
        if not is_url_allowed(hotel.direct_booking_url):
            continue
        valid_rooms = filter_by_budget(
            hotel.rooms,
            max_budget_inr=max_budget_inr,
            price_getter=lambda r: r.price_numeric,
            currency_getter=lambda r: r.currency,
        )
        if valid_rooms:
            hotel_dict = hotel.model_dump()
            hotel_dict["rooms"] = [r.model_dump() for r in valid_rooms]
            filtered_hotels.append(hotel_dict)

    return {
        "destination_id": resp.destination_id,
        "destination_name": resp.destination_name,
        "total_hotels": len(filtered_hotels),
        "hotels": filtered_hotels,
        "recommended_stay_tip": resp.recommended_stay_tip,
    }


def tool_search_trains(
    destination_code: str,
    budget: RequestBudget,
    origin_city: Optional[str] = None,
    max_budget_inr: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Wraps get_train_recommendations() with INR budget filtering and URL allowlist verification.
    """
    budget.record_tool_call(is_tavily=False)
    resp = get_train_recommendations(
        destination_code=destination_code,
        origin_city=origin_city,
    )

    filtered_trains: List[Dict[str, Any]] = []
    for train in resp.trains:
        if not is_url_allowed(train.direct_booking_url) or not is_url_allowed(train.irctc_url):
            continue
        valid_classes = filter_by_budget(
            train.classes,
            max_budget_inr=max_budget_inr,
            price_getter=lambda c: c.fare_numeric,
            currency_getter=lambda c: c.currency,
        )
        if valid_classes:
            t_dict = train.model_dump()
            t_dict["classes"] = [c.model_dump() for c in valid_classes]
            filtered_trains.append(t_dict)

    return {
        "origin_code": resp.origin_code,
        "origin_name": resp.origin_name,
        "destination_code": resp.destination_code,
        "destination_name": resp.destination_name,
        "total_trains": len(filtered_trains),
        "trains": filtered_trains,
        "travel_tip": resp.travel_tip,
    }


def tool_search_places(
    query: str,
    budget: RequestBudget,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Wraps detect_places_in_text() under per-request budget tracking."""
    budget.record_tool_call(is_tavily=False)
    return detect_places_in_text(query, user_lat=user_lat, user_lon=user_lon)


def tool_get_weather(query: str, budget: RequestBudget) -> Dict[str, Any]:
    """Wraps get_weather_context() under per-request budget tracking."""
    budget.record_tool_call(is_tavily=False)
    context_str, weather_data = get_weather_context(query)
    return {
        "context": context_str,
        "weather": weather_data,
    }
