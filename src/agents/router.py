"""
Stage 4 Router & Hybrid Orchestrator for /api/chat.

Routes requests cleanly without breaking existing RAG Q&A:
- Greetings / Out-of-scope (non-Odisha destination): fast deterministic response.
- Pure Odisha Info / Heritage / Weather Q&A: fast single-shot RAG via ask_chatbot().
- Trip Planning / Multi-step Travel & Booking: tightened GraphFlow
  (InputGate -> PlanningAgent -> TravelAgent -> OutputGateAgent -> SynthesisAgent),
  with automatic fallback to ask_chatbot() if the agent graph errors.
"""

import asyncio
import copy
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from weakref import WeakKeyDictionary

from src.agents.planning_travel import run_planning_travel_workflow
from src.chat import ask_chatbot
from src.places import detect_places_in_text, parse_origin_from_query
from src.retrieve import retrieve_relevant_chunks
from src.schemas import RequestBudget, TripPlanRequest
from src.tools.tavily_search import format_tavily_context, tool_tavily_search
from src.validators import ODISHA_DISTRICTS_AND_HUBS, is_odisha_destination

# Concurrency protection & itinerary TTL cache for high traffic (e.g. 100 concurrent users)
_ITINERARY_CACHE_LOCK = threading.Lock()
_ITINERARY_CACHE: Dict[Tuple[Any, ...], Tuple[Dict[str, Any], float]] = {}
_ITINERARY_CACHE_TTL_SECONDS = float(os.getenv("ITINERARY_CACHE_TTL_SECONDS", "1800"))
_LOOP_SEMAPHORES: "WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = WeakKeyDictionary()


def clear_itinerary_cache() -> None:
    """Clears the in-memory itinerary TTL cache (useful in tests)."""
    with _ITINERARY_CACHE_LOCK:
        _ITINERARY_CACHE.clear()


def _get_graphflow_semaphore() -> asyncio.Semaphore:
    """Returns a per-event-loop semaphore capping simultaneous GraphFlow LLM executions."""
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        limit = max(1, int(os.getenv("MAX_CONCURRENT_GRAPHFLOW", "5")))
        sem = asyncio.Semaphore(limit)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


def build_follow_up_suggestions(
    query: str,
    agent_mode: str,
    destination: Optional[str] = None,
    origin: Optional[str] = None,
    days: Optional[int] = None,
    max_budget_inr: Optional[int] = None,
    places: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """
    Zero-token deterministic follow-up query generator tailored to the current answer & topic.
    Never repeats the user's current query and uses history-focused prompts for history questions.
    """
    q_lower = (query or "").strip().lower()
    dest = destination or (places[0].get("name", "").split("(")[0].strip() if places else None)

    def _dedupe(items: List[str]) -> List[str]:
        norm_q = re.sub(r"[^\w\s]", "", q_lower).strip()
        out: List[str] = []
        seen = set()
        for item in items:
            norm_i = re.sub(r"[^\w\s]", "", item.lower()).strip()
            if norm_i and norm_i != norm_q and norm_i not in seen:
                seen.add(norm_i)
                out.append(item)
        return out[:4]

    if agent_mode == "scope_gate_decline":
        return _dedupe([
            "Plan a 3 days trip to Puri and Konark",
            "Plan a 2 days trip to Bhubaneswar",
            "Best eco-retreat places in Odisha",
        ])

    if agent_mode == "graphflow" and dest:
        suggestions: List[str] = []
        if not max_budget_inr:
            suggestions.append(f"Filter my {days or 3} days {dest} trip under ₹5000")
        if origin and origin.lower() == "bhubaneswar" and dest.lower() != "bhubaneswar":
            suggestions.append(f"Trains from Kolkata to {dest}")
        else:
            suggestions.append(f"Show live weather in {dest}")
        if dest.lower() == "puri":
            suggestions.append("Add Konark Sun Temple and Chilika Lake to this plan")
        elif dest.lower() == "bhubaneswar":
            suggestions.append("Add Puri Jagannath Temple and Konark to this plan")
        else:
            suggestions.append(f"Tell me the history of {dest}")
        if "hotel" not in q_lower and "stay" not in q_lower:
            suggestions.append(f"Best hotels and stays in {dest}")
        return _dedupe(suggestions)

    # Topic-aware follow-ups for RAG / Info Q&A
    if "barbati" in q_lower or "barabati" in q_lower:
        return _dedupe([
            "Who built Barabati Fort and its architecture?",
            "Role of Cuttack during British rule in Odisha",
            "What happened during the Kalinga war in 261 B.C.?",
            "Other historic forts and monuments in Odisha",
        ])
    if "kalinga" in q_lower or "ashoka" in q_lower:
        return _dedupe([
            "What are the Ashokan edicts at Dhauli?",
            "How did the Kalinga War influence Buddhism in Odisha?",
            "When was the Jagannath Temple at Puri built?",
            "Major historical dynasties of Odisha",
        ])
    if "jagannath" in q_lower and any(k in q_lower for k in ("dynasty", "built", "history", "when", "who")):
        return _dedupe([
            "Architectural features of Jagannath Temple Puri",
            "History of Konark Sun Temple and Ganga dynasty",
            "What are the major festivals of Jagannath Temple?",
            "Tell me about Lingaraj Temple history",
        ])
    if "agro-climatic" in q_lower or "rainfall" in q_lower or "climate" in q_lower:
        return _dedupe([
            "Major rivers and coastal plains of Odisha",
            "Best season to visit Odisha based on weather",
            "Eco-tourism zones and wildlife sanctuaries in Odisha",
        ])
    if any(k in q_lower for k in ("hotel", "stay", "accommodation", "resort", "room")):
        target = dest or "Odisha"
        return _dedupe([
            f"Plan a 2 days trip to {target}",
            f"Trains to {target} from Bhubaneswar",
            f"Top heritage attractions near {target}",
        ])
    if any(k in q_lower for k in ("weather", "temperature", "forecast")):
        target = dest or "Puri"
        return _dedupe([
            f"Best time to visit {target}",
            f"Plan a 2 days trip to {target}",
            f"Top attractions in {target}",
        ])
    if HISTORY_ONLY_INTENT_PATTERN.search(q_lower):
        target = dest or "Odisha"
        return _dedupe([
            f"Major dynasties that ruled {target}",
            f"Cultural heritage and folk arts of {target}",
            f"Historic monuments and temples in {target}",
            "What happened during the Kalinga war in 261 B.C.?",
        ])

    if dest:
        return _dedupe([
            f"History and culture of {dest}",
            f"Plan a 2 days trip to {dest}",
            f"Show live weather in {dest}",
        ])

    return _dedupe([
        "Plan a 3 days trip to Odisha",
        "Tell me about Konark Sun Temple",
        "What are the top eco-retreat spots in Odisha?",
    ])

TRIP_INTENT_PATTERN = re.compile(
    r"\b(plan\b.*\btrip|itinerary|day\s+trip|days?\s+in|nights?\s+in|"
    r"\d+\s*[- ]?(?:day'?s?|nights?)\s+(?:trip|itinerary|tour|plan)|"
    r"trip\s+(?:to|in|for|around)|"
    r"budget|book(?:ing)?\s+(?:a\s+)?(?:hotel|train|flight|room|ticket)|"
    r"(?:hotel|train|flight|ticket)\s*book(?:ing)?s?|tickets?|tockets?|"
    r"travel\s+from|flights?\s+from|trains?\s+from|"
    r"(?:best\s+)?(?:hotels?|stays?)(?:\s+and\s+(?:stays?|hotels?))?\s+in|"
    r"suggest.*\b(?:flight|train|hotel|stay|ticket|tocket|booking)s?\b)\b",
    re.IGNORECASE,
)

HISTORY_ONLY_INTENT_PATTERN = re.compile(
    r"\b(what\s+happened|when\s+was|who\s+built|dynasty|dynasties|history|historical|"
    r"ancient|kalinga\s+war|ashoka|british|maratha|battle|captured|founded|"
    r"agro[- ]climatic|rainfall|climate\s+zone|soil|crops?|folk\s+(?:art|dance)|culture|significance|architecture)\b",
    re.IGNORECASE,
)

FRESHNESS_INTENT_PATTERN = re.compile(
    r"\b(latest|new|recent|recently|current|currently|today|now|update|updates|updated|"
    r"2024|2025|2026|2027|policy|policies|scheme|schemes|expressway|highway|road|roads|"
    r"airport|food\s+festival|culinary|ticket\s+price|entry\s+fee|timing|timings|news|"
    r"sector|improve\w*|growth|develop\w*|modern\w*|initiative\w*|infrastructure|connectivity|ranking|statistics)\b",
    re.IGNORECASE,
)

PLACE_DISCOVERY_INTENT_PATTERN = re.compile(
    r"\b(where\s+to\s+visit|places?\s+to\s+(?:visit|see|explore)|best\s+places|tourist\s+(?:places|spots|attractions)|"
    r"destinations?|attractions?|visit|go\s+to|travel|reach|how\s+to\s+reach|distance|directions|hotels?|trains?|flights?|"
    r"plan|trip|itinerary|tour)\b",
    re.IGNORECASE,
)


def needs_live_freshness(
    query: str,
    retained_chunks: List[Dict[str, Any]],
    min_confident_score: float = 0.45,
) -> bool:
    """
    Determines whether a RAG query should be cross-validated/enriched with live Tavily search:
    - True when PDFs have no chunks or weak semantic match (top_score < min_confident_score), OR
    - True when the query asks about time-sensitive/evolving topics (policies, roads, festivals, etc.).
    """
    if FRESHNESS_INTENT_PATTERN.search(query):
        return True
    if not retained_chunks:
        return True
    top_score = max((float(c.get("score", 0.0)) for c in retained_chunks), default=0.0)
    return top_score < min_confident_score


def _extract_trip_params(query: str) -> Dict[str, Any]:
    """Extracts origin, destination, days, nights, travelers, and max_budget_inr from query text."""
    parsed_origin = parse_origin_from_query(query)
    origin_assumed = parsed_origin is None
    origin = parsed_origin[2] if parsed_origin else "Bhubaneswar"

    # Extract destination after 'to <dest>' or 'in <dest>' or known Odisha hub
    destination: Optional[str] = None
    destination_assumed = False
    to_match = re.search(
        r"\b(?:to|in|visit|explore)\s+([A-Za-z][A-Za-z\s]{1,35}?)(?:\s+(?:from|for|under|within|with|\d+|\?|$))",
        query,
        re.IGNORECASE,
    )
    if to_match:
        candidate = to_match.group(1).strip()
        if candidate.lower() not in ("odisha", "orissa", "a trip", "trip"):
            destination = candidate

    if not destination:
        lower_q = query.lower()
        for hub in ODISHA_DISTRICTS_AND_HUBS:
            if hub in ("odisha", "orissa", "bbs", "bbsr", "bbi"):
                continue
            if re.search(r"\b" + re.escape(hub) + r"\b", lower_q):
                if hub.lower() != origin.lower():
                    destination = hub.title()
                    break

    # State-wide Odisha trip (e.g. "plan for 3 day's trip in odisha") -> Golden Triangle hub (Puri)
    if not destination and re.search(r"\b(odisha|orissa|odihsa|odhisa)\b", query, re.IGNORECASE):
        destination = "Puri"
        destination_assumed = True

    day_match = re.search(r"\b(\d{1,2})\s*[- ]?(?:day'?s?|days)\b", query, re.IGNORECASE)
    night_match = re.search(r"\b(\d{1,2})\s*[- ]?(?:night'?s?|nights)\b", query, re.IGNORECASE)
    if day_match and night_match:
        days = max(1, min(int(day_match.group(1)), 31))
        nights = max(1, min(int(night_match.group(1)), 30))
    elif day_match:
        days = max(1, min(int(day_match.group(1)), 31))
        nights = max(1, days - 1)
    elif night_match:
        nights = max(1, min(int(night_match.group(1)), 30))
        days = nights + 1
    else:
        days = 3
        nights = 2

    travelers = 1
    t_match = re.search(r"\b(\d{1,2})\s*(?:adult|adults|person|people|traveler|travelers|pax)\b", query, re.IGNORECASE)
    if t_match:
        travelers = max(1, min(int(t_match.group(1)), 20))

    max_budget_inr: Optional[int] = None
    b_match = re.search(
        r"(?:under|below|within|budget|max)\s*(?:of\s*)?(?:rs\.?|inr|₹)?\s*([\d,]{3,8})",
        query,
        re.IGNORECASE,
    )
    if b_match:
        try:
            val = int(b_match.group(1).replace(",", ""))
            if val > 0:
                max_budget_inr = val
        except ValueError:
            pass

    return {
        "origin": origin,
        "origin_assumed": origin_assumed,
        "destination": destination,
        "destination_assumed": destination_assumed,
        "days": days,
        "nights": nights,
        "travelers": travelers,
        "max_budget_inr": max_budget_inr,
    }


def _categorize_tavily_result(title: str, content: str) -> str:
    """Heuristically maps a Tavily web snippet to a user-friendly travel source category."""
    blob = f"{title} {content}".lower()
    if any(k in blob for k in ("hotel", "resort", "hostel", "stay", "accommodation", "panthanivas", "room", "night")):
        return "Accommodation"
    if any(k in blob for k in ("food", "thali", "meal", "restaurant", "cuisine", "mahaprasad", "dining", "breakfast")):
        return "Food"
    if any(k in blob for k in ("bus", "cab", "taxi", "auto", "local transport", "car rental", "bike", "sightseeing")):
        return "Local Transport"
    if any(k in blob for k in ("train", "flight", "airport", "railway", "irctc", "express")):
        return "Intercity Travel"
    return "Live Web Updates"


def _build_sources_by_category(
    validated_data: Optional[Dict[str, Any]] = None,
    rag_sources: Optional[List[Dict[str, Any]]] = None,
    tavily_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Dict[str, str]]]:
    """
    Groups evidence from PDFs, Hotel/Train/Flight tools, and Tavily web search
    into categorized claim cards with PDF GROUNDED / ESTIMATED / VERIFIED / UNVERIFIED status.
    """
    categories: Dict[str, List[Dict[str, str]]] = {}

    def _add(cat: str, title: str, claim: str, status: str, url: str = "") -> None:
        categories.setdefault(cat, []).append({
            "title": title,
            "claim": claim,
            "status": status,
            "url": url,
        })

    if validated_data:
        hotels = (validated_data.get("hotels") or {}).get("hotels") or []
        for h in hotels[:2]:
            rooms = h.get("rooms") or []
            if not rooms:
                continue
            r = min(rooms, key=lambda x: x.get("price_numeric", 0))
            st = "ESTIMATED" if r.get("is_estimated", True) else "VERIFIED"
            _add(
                "Accommodation",
                h.get("hotel_name", "Odisha Stay"),
                f"{r.get('room_type', 'Room')} at ₹{int(r.get('price_numeric', 0)):,}/night ({r.get('meal_plan', 'Stay')}).",
                st,
                h.get("direct_booking_url", ""),
            )

        trains = (validated_data.get("trains") or {}).get("trains") or []
        for t in trains[:2]:
            classes = t.get("classes") or []
            if not classes:
                continue
            c = min(classes, key=lambda x: x.get("fare_numeric", 0))
            st = "ESTIMATED" if c.get("is_estimated", True) else "VERIFIED"
            _add(
                "Intercity Travel",
                f"{t.get('train_name', 'Train')} (#{t.get('train_number', '')})",
                f"{c.get('class_name', '')} ({c.get('travel_class', '')}) estimated fare ₹{int(c.get('fare_numeric', 0)):,} ({t.get('duration', '')}).",
                st,
                t.get("irctc_url") or t.get("direct_booking_url", ""),
            )

        flights = (validated_data.get("flights") or {}).get("flights") or []
        if flights and not trains:
            for f in flights[:2]:
                st = "ESTIMATED" if f.get("is_estimated", True) else "VERIFIED"
                _add(
                    "Intercity Travel",
                    f"{f.get('airline', 'Flight')} ({f.get('flight_number', '')})",
                    f"{f.get('origin_code', '')} → {f.get('destination_code', '')} fare ₹{int(f.get('price_numeric', 0)):,} ({f.get('duration', '')}).",
                    st,
                    f.get("direct_booking_url", ""),
                )

    for src in (rag_sources or [])[:3]:
        meta = src.get("metadata") or {}
        doc_name = meta.get("source_file") or meta.get("document_title") or "Odisha Tourism PDF"
        pages = meta.get("page_numbers")
        page_label = f" (p. {pages})" if pages else ""
        snippet = (src.get("text") or "").replace("\n", " ").strip()
        if len(snippet) > 150:
            snippet = snippet[:147].rstrip() + "..."
        _add("Attractions & Heritage", f"{doc_name}{page_label}", snippet, "PDF GROUNDED", "")

    tav = tavily_res or ((validated_data or {}).get("tavily") if validated_data else None)
    if tav and tav.get("status") == "ok":
        for item in (tav.get("results") or [])[:3]:
            title = item.get("title") or "Web Source"
            content = (item.get("content") or "").replace("\n", " ").strip()
            if len(content) > 160:
                content = content[:157].rstrip() + "..."
            cat = _categorize_tavily_result(title, content)
            url = item.get("url") or item.get("source_url") or ""
            _add(cat, title, content, "UNVERIFIED", url)

    return categories


def _select_cheapest_hotel_and_transit(
    validated_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Selects the exact cheapest hotel+room and train+class (or flight) across ALL
    validated results so OutputGateAgent, Cost Breakdown, and HITL cards always match.
    """
    if not validated_data:
        return {"hotel": None, "room": None, "train": None, "train_class": None, "flight": None}

    best_hotel, best_room = None, None
    for h in ((validated_data.get("hotels") or {}).get("hotels") or []):
        for r in (h.get("rooms") or []):
            if best_room is None or r.get("price_numeric", 0) < best_room.get("price_numeric", 0):
                best_hotel, best_room = h, r

    best_train, best_class = None, None
    for t in ((validated_data.get("trains") or {}).get("trains") or []):
        for c in (t.get("classes") or []):
            if best_class is None or c.get("fare_numeric", 0) < best_class.get("fare_numeric", 0):
                best_train, best_class = t, c

    best_flight = None
    flights = (validated_data.get("flights") or {}).get("flights") or []
    if flights and not best_train:
        best_flight = min(flights, key=lambda x: x.get("price_numeric", 0))

    return {
        "hotel": best_hotel,
        "room": best_room,
        "train": best_train,
        "train_class": best_class,
        "flight": best_flight,
    }


def _build_cost_breakdown(
    validated_data: Optional[Dict[str, Any]],
    origin_assumed: bool,
    nights: int,
    travelers: int,
) -> List[Dict[str, Any]]:
    """Builds transparent category-by-category cost breakdown cards matching OutputGateAgent."""
    if not validated_data:
        return []
    cards: List[Dict[str, Any]] = []
    picked = _select_cheapest_hotel_and_transit(validated_data)

    if picked["hotel"] and picked["room"]:
        h, r = picked["hotel"], picked["room"]
        unit = int(r.get("price_numeric", 0))
        total = unit * max(1, nights)
        cards.append({
            "category": "Accommodation",
            "amount_label": f"~₹{total:,}",
            "status": "ESTIMATED" if r.get("is_estimated", True) else "VERIFIED",
            "detail": f"₹{unit:,}/night × {nights} night(s) = ₹{total:,} ({h.get('hotel_name', '')} — {r.get('room_type', '')}).",
        })

    if picked["train"] and picked["train_class"]:
        t, c = picked["train"], picked["train_class"]
        unit = int(c.get("fare_numeric", 0))
        total = unit * max(1, travelers)
        origin_note = " (assumed origin: Bhubaneswar)" if origin_assumed else ""
        cards.append({
            "category": "Intercity Travel",
            "amount_label": f"~₹{total:,}",
            "status": "ESTIMATED" if c.get("is_estimated", True) else "VERIFIED",
            "detail": f"Train {t.get('train_name', '')} ({c.get('travel_class', '')}): ₹{unit:,} × {travelers} traveler(s) = ₹{total:,}{origin_note}.",
        })
    elif picked["flight"]:
        f = picked["flight"]
        unit = int(f.get("price_numeric", 0))
        total = unit * max(1, travelers)
        origin_note = " (assumed origin: Bhubaneswar)" if origin_assumed else ""
        cards.append({
            "category": "Intercity Travel",
            "amount_label": f"~₹{total:,}",
            "status": "ESTIMATED" if f.get("is_estimated", True) else "VERIFIED",
            "detail": f"Flight ({f.get('origin_code', '')}→{f.get('destination_code', '')}): ₹{unit:,} × {travelers} traveler(s) = ₹{total:,}{origin_note}.",
        })
    elif origin_assumed:
        cards.append({
            "category": "Intercity Travel",
            "amount_label": "EXCLUDED",
            "status": "EXCLUDED",
            "detail": "Origin city not provided; specify your departure city to confirm intercity fares.",
        })

    return cards


def _build_validation_notes(
    params: Dict[str, Any],
    budget_eval: Optional[Dict[str, Any]],
    tavily_res: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generates transparent validation notes explaining assumptions and data confidence."""
    notes: List[str] = []
    if params.get("origin_assumed"):
        notes.append("Origin city not provided; defaulted to Bhubaneswar. Intercity travel is excluded until you share your departure city.")
    if params.get("destination_assumed"):
        notes.append("State-wide Odisha request mapped to the Puri / Golden Triangle circuit.")
    if budget_eval and budget_eval.get("estimated_total_inr", 0) > 0:
        notes.append("Hotel and transit prices are benchmark estimates; verify live rates on the official portal before paying.")
    if not params.get("max_budget_inr"):
        notes.append("No budget cap specified; reply with a budget (e.g., 'under ₹12,000') to filter options.")
    if tavily_res and tavily_res.get("status") == "ok" and tavily_res.get("results"):
        notes.append("Live web snippets from Tavily are marked UNVERIFIED; review their source links before booking.")
    return notes


def _extract_hitl_booking_options(
    validated_data: Optional[Dict[str, Any]],
    origin: str,
    destination: str,
    nights: int,
    travelers: int,
) -> List[Dict[str, Any]]:
    """Builds compact, validated booking options matching OutputGateAgent's exact cheapest picks."""
    if not validated_data:
        return []
    options: List[Dict[str, Any]] = []
    picked = _select_cheapest_hotel_and_transit(validated_data)

    if picked["hotel"] and picked["room"]:
        h, cheapest = picked["hotel"], picked["room"]
        unit_price = int(cheapest.get("price_numeric", 0))
        if unit_price > 0:
            hotel_name = h.get("hotel_name", "OTDC Partner Stay")
            options.append({
                "booking_type": "hotel",
                "provider_name": hotel_name,
                "item_summary": f"{cheapest.get('room_type', 'Standard Room')} ({nights} night{'s' if nights != 1 else ''})",
                "origin": None,
                "destination": destination,
                "travelers": travelers,
                "total_inr": unit_price * max(1, nights),
                "is_estimated": bool(cheapest.get("is_estimated", True)),
                "cancellation_policy": cheapest.get("cancellation_policy", "Refer to provider terms before final payment."),
                "portal_url": h.get("direct_booking_url", ""),
                "deep_link_url": f"https://www.google.com/travel/search?q={hotel_name.replace(' ', '+')}+{destination.replace(' ', '+')}+Odisha",
            })

    if picked["train"] and picked["train_class"]:
        t, cheapest_cls = picked["train"], picked["train_class"]
        unit_fare = int(cheapest_cls.get("fare_numeric", 0))
        if unit_fare > 0:
            orig_code = t.get("origin_station_code") or "BBS"
            dest_code = t.get("destination_station_code") or "PURI"
            options.append({
                "booking_type": "train",
                "provider_name": f"{t.get('train_name', 'Express Train')} (#{t.get('train_number', '')})",
                "item_summary": f"{cheapest_cls.get('class_name', '')} ({cheapest_cls.get('travel_class', '')}) × {travelers}",
                "origin": orig_code,
                "destination": t.get("destination_station_name") or destination,
                "travelers": travelers,
                "total_inr": unit_fare * max(1, travelers),
                "is_estimated": bool(cheapest_cls.get("is_estimated", True)),
                "cancellation_policy": "Standard IRCTC cancellation rules apply.",
                "portal_url": t.get("irctc_url") or t.get("direct_booking_url", ""),
                "deep_link_url": f"https://www.ixigo.com/trains/trains-list?origin={orig_code}&destination={dest_code}",
            })
    elif picked["flight"]:
        f = picked["flight"]
        unit_fare = int(f.get("price_numeric", 0))
        if unit_fare > 0:
            options.append({
                "booking_type": "flight",
                "provider_name": f"{f.get('airline', 'Airline')} ({f.get('flight_number', '')})",
                "item_summary": f"{f.get('origin_code', origin)} → {f.get('destination_code', destination)} × {travelers}",
                "origin": f.get("origin_code") or origin,
                "destination": destination,
                "travelers": travelers,
                "total_inr": unit_fare * max(1, travelers),
                "is_estimated": bool(f.get("is_estimated", True)),
                "cancellation_policy": "Refer to airline fare rules before final payment.",
                "portal_url": f.get("direct_booking_url", ""),
                "deep_link_url": f"https://www.google.com/travel/flights?q=Flights+from+{f.get('origin_code', origin)}+to+{f.get('destination_code', destination)}",
            })

    return options


def _extract_dest_from_history(chat_history: Optional[List[Dict[str, str]]]) -> Optional[str]:
    """Looks up the most recent Odisha destination in recent chat history for follow-up booking turns."""
    if not chat_history:
        return None
    for msg in reversed(chat_history[-6:]):
        content = (msg.get("content") or "").lower()
        for hub in ODISHA_DISTRICTS_AND_HUBS:
            if hub in ("odisha", "orissa", "bbs", "bbsr", "bbi"):
                continue
            if re.search(r"\b" + re.escape(hub) + r"\b", content):
                return hub.title()
        if re.search(r"\b(odisha|orissa)\b", content):
            return "Puri"
    return None


def classify_query_route(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Deterministic router deciding between 'rag_qa', 'trip_plan', and 'out_of_scope'.
    """
    if TRIP_INTENT_PATTERN.search(query):
        params = _extract_trip_params(query)
        dest = params["destination"]
        if dest and not is_odisha_destination(dest):
            return {"route": "out_of_scope", "params": params}
        if not dest:
            hist_dest = _extract_dest_from_history(chat_history)
            if hist_dest:
                params["destination"] = hist_dest
                dest = hist_dest
        if dest:
            return {"route": "trip_plan", "params": params}
    return {"route": "rag_qa", "params": {}}


async def route_chat_request(
    query: str,
    top_k: int = 5,
    max_context_chars: int = 8000,
    chat_history: Optional[List[Dict[str, str]]] = None,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    model_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Hybrid Router:
    - 'out_of_scope': immediate Odisha-only boundary response.
    - 'trip_plan': runs GraphFlow (PlanningAgent -> TravelAgent -> OutputGateAgent -> SynthesisAgent),
      falling back cleanly to ask_chatbot() on error.
    - 'rag_qa': runs ask_chatbot() directly (fast RAG + weather + places).
    """
    decision = classify_query_route(query, chat_history=chat_history)
    route = decision["route"]

    if route == "out_of_scope":
        dest = decision["params"].get("destination", "that destination")
        return {
            "query": query,
            "answer": (
                f"I specialize exclusively in Odisha tourism, heritage, and travel planning. "
                f"I cannot plan trips or bookings for **{dest}**, as it is outside Odisha.\n\n"
                "If you would like to plan a journey to **Puri, Konark, Bhubaneswar, Chilika, Rourkela, or Sambalpur**, "
                "I will be delighted to help!"
            ),
            "sources": [],
            "budget": {
                "total_retained": 0,
                "packed_count": 0,
                "omitted_count": 0,
                "total_chars": 0,
                "budget_cap": max_context_chars,
                "budget_hit": False,
            },
            "dynamic_place": None,
            "weather": None,
            "places": [],
            "agent_mode": "scope_gate_decline",
            "follow_up_suggestions": build_follow_up_suggestions(query, "scope_gate_decline"),
        }

    graphflow_fallback = False
    fallback_reason = ""
    if route == "trip_plan":
        params = decision["params"]
        cache_key = (
            params["origin"].strip().lower(),
            params["destination"].strip().lower(),
            params["days"],
            params["nights"],
            params["travelers"],
            params["max_budget_inr"],
        )
        now_mono = time.monotonic()
        cached_hit = False
        gf_result: Optional[Dict[str, Any]] = None

        if model_client is None:
            with _ITINERARY_CACHE_LOCK:
                entry = _ITINERARY_CACHE.get(cache_key)
                if entry is not None and (now_mono - entry[1]) < _ITINERARY_CACHE_TTL_SECONDS:
                    gf_result = copy.deepcopy(entry[0])
                    cached_hit = True

        try:
            if gf_result is None:
                req = TripPlanRequest(
                    origin=params["origin"],
                    destination=params["destination"],
                    travelers=params["travelers"],
                    max_budget_inr=params["max_budget_inr"],
                )
                sem = _get_graphflow_semaphore()
                acquire_timeout = float(os.getenv("GRAPHFLOW_QUEUE_TIMEOUT", "15"))
                await asyncio.wait_for(sem.acquire(), timeout=acquire_timeout)
                try:
                    gf_result = await run_planning_travel_workflow(
                        req=req,
                        user_query=query,
                        model_client=model_client,
                        nights=params["nights"],
                        days=params["days"],
                    )
                finally:
                    sem.release()
                if model_client is None:
                    with _ITINERARY_CACHE_LOCK:
                        _ITINERARY_CACHE[cache_key] = (copy.deepcopy(gf_result), time.monotonic())
            places = gf_result.get("places") or detect_places_in_text(
                query,
                dynamic_place_tag=params["destination"],
                answer_text=gf_result.get("answer", ""),
                user_lat=user_lat,
                user_lon=user_lon,
            )
            validated_data = gf_result.get("validated_data") or {}
            hitl_options = _extract_hitl_booking_options(
                validated_data=validated_data,
                origin=params["origin"],
                destination=params["destination"],
                nights=params["nights"],
                travelers=params["travelers"],
            )
            sources_by_category = _build_sources_by_category(
                validated_data=validated_data,
                rag_sources=gf_result.get("sources", []),
                tavily_res=validated_data.get("tavily"),
            )
            cost_breakdown = _build_cost_breakdown(
                validated_data=validated_data,
                origin_assumed=params.get("origin_assumed", False),
                nights=params["nights"],
                travelers=params["travelers"],
            )
            validation_notes = _build_validation_notes(
                params=params,
                budget_eval=gf_result.get("budget_evaluation"),
                tavily_res=validated_data.get("tavily"),
            )
            return {
                "query": query,
                "answer": gf_result["answer"],
                "sources": gf_result.get("sources", []),
                "budget": {
                    "total_retained": len(gf_result.get("sources", [])),
                    "packed_count": len(gf_result.get("sources", [])),
                    "omitted_count": 0,
                    "total_chars": sum(len(s.get("text", "")) for s in gf_result.get("sources", [])),
                    "budget_cap": max_context_chars,
                    "budget_hit": False,
                },
                "dynamic_place": params["destination"],
                "weather": gf_result.get("weather"),
                "places": places,
                "agent_mode": "graphflow",
                "cache_hit": cached_hit,
                "budget_evaluation": gf_result.get("budget_evaluation"),
                "trip_summary": {
                    "origin": params["origin"],
                    "origin_assumed": params.get("origin_assumed", False),
                    "destination": params["destination"],
                    "destination_assumed": params.get("destination_assumed", False),
                    "days": params["days"],
                    "nights": params["nights"],
                    "travelers": params["travelers"],
                    "max_budget_inr": params["max_budget_inr"],
                },
                "hitl_options": hitl_options,
                "sources_by_category": sources_by_category,
                "cost_breakdown": cost_breakdown,
                "validation_notes": validation_notes,
                "follow_up_suggestions": build_follow_up_suggestions(
                    query=query,
                    agent_mode="graphflow",
                    destination=params["destination"],
                    origin=params["origin"],
                    days=params["days"],
                    max_budget_inr=params["max_budget_inr"],
                    places=places,
                ),
            }
        except Exception as e:
            graphflow_fallback = True
            fallback_reason = str(e)[:180]
            print(f"[Router Notice] GraphFlow fallback to RAG chat ({e}).")

    # Default / Fallback: Hybrid RAG + Live Freshness Enrichment (Tavily)
    greeting_tokens = set(re.findall(r"\b\w+\b", query.lower()))
    is_greeting = bool(
        greeting_tokens
        and greeting_tokens.issubset({
            "hello", "hi", "hey", "namaste", "namaskar", "greetings",
            "good", "morning", "evening", "afternoon", "there", "you", "utkala", "assistant",
        })
    )

    pre_retrieved: Optional[List[Dict[str, Any]]] = None
    extra_context: Optional[str] = None
    tavily_res: Optional[Dict[str, Any]] = None
    live_web_used = False

    if not is_greeting:
        try:
            pre_retrieved = retrieve_relevant_chunks(query, top_k=top_k)
        except Exception as e:
            print(f"[Router Notice] Pre-retrieval skipped ({e}).")
            pre_retrieved = None

        if pre_retrieved is not None and needs_live_freshness(query, pre_retrieved):
            tavily_budget = RequestBudget(max_agent_turns=1, max_tool_calls=1, max_tavily_calls=1)
            tavily_res = tool_tavily_search(query=query, budget=tavily_budget, max_results=3)
            formatted = format_tavily_context(tavily_res)
            if formatted:
                extra_context = formatted
                live_web_used = True

    response = ask_chatbot(
        query=query,
        top_k=top_k,
        max_context_chars=max_context_chars,
        chat_history=chat_history,
        pre_retrieved_chunks=pre_retrieved,
        extra_context=extra_context,
    )
    if isinstance(response, dict):
        dyn_place_name = response.get("dynamic_place")
        answer_text = response.get("answer", "")
        is_history_only = bool(
            HISTORY_ONLY_INTENT_PATTERN.search(query)
            and not PLACE_DISCOVERY_INTENT_PATTERN.search(query)
        )
        should_scan_answer = bool(dyn_place_name or graphflow_fallback or PLACE_DISCOVERY_INTENT_PATTERN.search(query))
        if is_history_only and not graphflow_fallback:
            response["places"] = []
        else:
            response["places"] = detect_places_in_text(
                query,
                dynamic_place_tag=dyn_place_name,
                answer_text=answer_text if should_scan_answer else None,
                user_lat=user_lat,
                user_lon=user_lon,
            )
        response["agent_mode"] = "rag_hybrid_fresh" if live_web_used else "rag_direct"
        response["live_web_used"] = live_web_used
        if graphflow_fallback:
            response["graphflow_fallback"] = True
            response["fallback_reason"] = fallback_reason
        if live_web_used or graphflow_fallback:
            response["sources_by_category"] = _build_sources_by_category(
                rag_sources=response.get("sources", []),
                tavily_res=tavily_res,
            )
            response["validation_notes"] = _build_validation_notes(
                params=decision.get("params") or {},
                budget_eval=None,
                tavily_res=tavily_res,
            )
        response["follow_up_suggestions"] = build_follow_up_suggestions(
            query=query,
            agent_mode=response["agent_mode"],
            destination=dyn_place_name or (decision.get("params") or {}).get("destination"),
            places=response.get("places"),
        )
    return response
