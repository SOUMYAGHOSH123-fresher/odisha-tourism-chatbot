"""
Stage 3: Tightened GraphFlow (PlanningAgent -> TravelAgent -> Output Gate -> SynthesisAgent).

Design guarantees:
1. Input Gate: validate_trip_inputs() runs before any AutoGen agent starts.
2. PlanningAgent outputs only a lightweight TripSkeleton (no invented prices/schedules).
3. TravelAgent is strictly search-only (tool_search_* / tool_retrieve_rag_context / tool_get_weather).
4. RequestBudget is bound via per-request closures (with threading.Lock) — zero globals or bare ContextVar.
5. Python Output Gate separates verified vs. estimated INR totals and filters all URLs.
6. SynthesisAgent writes the final itinerary strictly from validated tool outputs.
"""

import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from autogen_agentchat.agents import AssistantAgent, BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.messages import BaseChatMessage, TextMessage
from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
from autogen_core import CancellationToken
from autogen_ext.models.openai import OpenAIChatCompletionClient
from pydantic import BaseModel, Field

from src.places import ODISHA_RAILWAY_STATIONS
from src.schemas import BudgetEvaluation, RequestBudget, TripPlanRequest
from src.tools import (
    tool_get_weather,
    tool_retrieve_rag_context,
    tool_search_flights,
    tool_search_hotels,
    tool_search_places,
    tool_search_trains,
    tool_tavily_search,
)
from src.validators import evaluate_budget_breakdown, is_url_allowed, validate_trip_inputs


class TripSkeleton(BaseModel):
    """Lightweight trip structure produced by PlanningAgent before tool searches."""
    origin: str
    destination: str
    days: int = Field(3, ge=1, le=31)
    nights: int = Field(2, ge=1, le=30)
    areas: List[str] = Field(default_factory=list)
    transit_modes_needed: List[str] = Field(default_factory=lambda: ["train"])
    rag_focus_query: str


def get_autogen_model_client(
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
) -> OpenAIChatCompletionClient:
    """Builds an AutoGen OpenAIChatCompletionClient using Groq or OpenAI credentials."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key.startswith("gsk_"):
        model = model_override or os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        token_cap = max_tokens_override or (2500 if "gpt-oss" in model else 2048)
        return OpenAIChatCompletionClient(
            model=model,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_tokens=token_cap,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown",
                "structured_output": True,
            },
        )

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key and openai_key.startswith("sk-"):
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return OpenAIChatCompletionClient(model=model, api_key=openai_key)

    raise RuntimeError(
        "No LLM API key found! Set GROQ_API_KEY or OPENAI_API_KEY in .env."
    )


def _resolve_station_code(destination: str) -> str:
    clean = (destination or "").lower().strip()
    for stn in ODISHA_RAILWAY_STATIONS:
        if stn["code"].lower() in clean or stn["name"].split("(")[0].strip().lower() in clean:
            return stn["code"]
    if "konark" in clean or "chilika" in clean:
        return "PURI"
    return "BBS"


def build_travel_tool_closures(
    budget: RequestBudget,
    collector: Dict[str, Any],
    max_budget_inr: Optional[int] = None,
) -> List[Callable[..., str]]:
    """
    Creates per-request, search-only tool closures bound to `budget` and `collector`.
    Avoids module globals and bare ContextVar across autogen_core worker threads.
    """

    def search_rag_info(query: str) -> str:
        """Search verified Odisha Tourism PDF knowledge base for attractions, heritage, and travel info."""
        res = tool_retrieve_rag_context(query=query, budget=budget, top_k=4, max_context_chars=1800)
        collector["rag"] = res
        return json.dumps({
            "retained_count": res["retained_count"],
            "top_score": res["top_score"],
            "context": res["context"],
        }, ensure_ascii=False)

    def search_trains(destination: str, origin_city: str = "Bhubaneswar") -> str:
        """Search train routes, schedules, and INR fares to an Odisha destination."""
        dest_code = _resolve_station_code(destination)
        res = tool_search_trains(
            destination_code=dest_code,
            budget=budget,
            origin_city=origin_city,
            max_budget_inr=max_budget_inr,
        )
        collector["trains"] = res
        compact_trains = [
            {
                "name": t.get("train_name"),
                "no": t.get("train_number"),
                "dep": t.get("departure_time"),
                "arr": t.get("arrival_time"),
                "dur": t.get("duration"),
                "classes": [
                    {"cls": c.get("travel_class"), "fare_inr": c.get("fare_numeric"), "est": c.get("is_estimated", True)}
                    for c in (t.get("classes") or [])[:2]
                ],
                "url": t.get("irctc_url") or t.get("direct_booking_url"),
            }
            for t in (res.get("trains") or [])[:3]
        ]
        return json.dumps({
            "origin": res.get("origin_code"),
            "destination": res.get("destination_code"),
            "total": res.get("total_trains", 0),
            "trains": compact_trains,
        }, ensure_ascii=False)

    def search_flights(origin_city: str, destination: str) -> str:
        """Search benchmark flight options from an origin city into Odisha airports (BBI, JRG, JPY, RRK)."""
        res = tool_search_flights(
            origin_city=origin_city,
            destination_city=destination,
            budget=budget,
            max_budget_inr=max_budget_inr,
        )
        collector["flights"] = res
        compact_flights = [
            {
                "airline": f.get("airline"),
                "no": f.get("flight_number"),
                "route": f"{f.get('origin_code')}->{f.get('destination_code')}",
                "dur": f.get("duration"),
                "fare_inr": f.get("price_numeric"),
                "est": f.get("is_estimated", True),
                "url": f.get("direct_booking_url"),
            }
            for f in (res.get("flights") or [])[:3]
        ]
        return json.dumps({
            "origin": res.get("origin_code"),
            "destination": res.get("destination_code"),
            "total": res.get("total_flights", 0),
            "flights": compact_flights,
        }, ensure_ascii=False)

    def search_hotels(destination: str) -> str:
        """Search OTDC Panthanivas, Eco-Retreats, and local hotels at an Odisha destination."""
        res = tool_search_hotels(
            destination=destination,
            budget=budget,
            max_budget_inr=max_budget_inr,
        )
        collector["hotels"] = res
        compact_hotels = [
            {
                "name": h.get("hotel_name"),
                "type": h.get("property_type"),
                "rating": h.get("rating"),
                "dist": h.get("distance_to_attraction"),
                "rooms": [
                    {
                        "type": r.get("room_type"),
                        "price_inr": r.get("price_numeric"),
                        "meal": r.get("meal_plan"),
                        "est": r.get("is_estimated", True),
                    }
                    for r in (h.get("rooms") or [])[:2]
                ],
                "url": h.get("direct_booking_url"),
            }
            for h in (res.get("hotels") or [])[:2]
        ]
        return json.dumps({
            "destination": res.get("destination_name"),
            "total": res.get("total_hotels", 0),
            "hotels": compact_hotels,
        }, ensure_ascii=False)

    def search_places(query: str) -> str:
        """Resolve Odisha tourist landmarks with GPS coordinates, distances, and map links."""
        res = tool_search_places(query=query, budget=budget)
        collector["places"] = res
        compact_places = [
            {
                "name": p.get("name"),
                "district": p.get("district"),
                "dist_km": p.get("distance_from_bbsr_km"),
                "rail": p.get("nearest_station_code"),
            }
            for p in (res[:4] if isinstance(res, list) else [])
        ]
        return json.dumps(compact_places, ensure_ascii=False)

    def get_weather(query: str) -> str:
        """Get live Open-Meteo weather and forecast for an Odisha destination."""
        res = tool_get_weather(query=query, budget=budget)
        collector["weather"] = res
        w = res.get("weather") if isinstance(res, dict) else None
        compact = {
            "location": w.get("location"),
            "temp_c": w.get("temperature"),
            "cond": w.get("condition"),
            "humidity": w.get("humidity"),
        } if isinstance(w, dict) else res
        return json.dumps(compact, ensure_ascii=False)

    def web_search_fallback(query: str) -> str:
        """Fallback live web search via Tavily ONLY when RAG context is missing or live dates are needed."""
        res = tool_tavily_search(query=query, budget=budget, max_results=2)
        collector["tavily"] = res
        compact_results = [
            {
                "title": item.get("title"),
                "snippet": (item.get("content") or "")[:220],
                "url": item.get("url") or item.get("source_url") or "",
            }
            for item in (res.get("results") or [])[:2]
        ]
        return json.dumps({
            "status": res.get("status"),
            "answer": (res.get("answer") or "")[:250],
            "results": compact_results,
        }, ensure_ascii=False)

    return [
        search_rag_info,
        search_trains,
        search_flights,
        search_hotels,
        search_places,
        get_weather,
        web_search_fallback,
    ]


class _CostEntry(BaseModel):
    price: int
    is_estimated: bool
    currency: str = "INR"


def run_output_gate(
    collector: Dict[str, Any],
    max_budget_inr: Optional[int] = None,
    nights: int = 1,
    travelers: int = 1,
) -> Dict[str, Any]:
    """
    Deterministic Python Output Gate:
    1. Filters all URLs in collected results against ALLOWED_BOOKING_DOMAINS.
    2. Computes separate verified vs. estimated INR totals for the lowest-cost stay + transit
       (scaled by nights for stay and travelers for transit).
    """
    cost_entries: List[_CostEntry] = []

    hotels_data = collector.get("hotels")
    if hotels_data and hotels_data.get("hotels"):
        valid_hotels = []
        cheapest_room: Optional[Dict[str, Any]] = None
        for h in hotels_data["hotels"]:
            if not is_url_allowed(h.get("direct_booking_url", "")):
                continue
            valid_hotels.append(h)
            for r in h.get("rooms", []):
                if cheapest_room is None or r["price_numeric"] < cheapest_room["price_numeric"]:
                    cheapest_room = r
        hotels_data["hotels"] = valid_hotels
        hotels_data["total_hotels"] = len(valid_hotels)
        if cheapest_room:
            cost_entries.append(_CostEntry(
                price=cheapest_room["price_numeric"] * max(1, nights),
                is_estimated=bool(cheapest_room.get("is_estimated", True)),
                currency=cheapest_room.get("currency", "INR"),
            ))

    trains_data = collector.get("trains")
    if trains_data and trains_data.get("trains"):
        valid_trains = []
        cheapest_fare: Optional[Dict[str, Any]] = None
        for t in trains_data["trains"]:
            if not is_url_allowed(t.get("direct_booking_url", "")):
                continue
            valid_trains.append(t)
            for c in t.get("classes", []):
                if cheapest_fare is None or c["fare_numeric"] < cheapest_fare["fare_numeric"]:
                    cheapest_fare = c
        trains_data["trains"] = valid_trains
        trains_data["total_trains"] = len(valid_trains)
        if cheapest_fare:
            cost_entries.append(_CostEntry(
                price=cheapest_fare["fare_numeric"] * max(1, travelers),
                is_estimated=bool(cheapest_fare.get("is_estimated", True)),
                currency=cheapest_fare.get("currency", "INR"),
            ))

    flights_data = collector.get("flights")
    if flights_data and flights_data.get("flights"):
        valid_flights = [
            f for f in flights_data["flights"]
            if is_url_allowed(f.get("direct_booking_url", ""))
        ]
        flights_data["flights"] = valid_flights
        flights_data["total_flights"] = len(valid_flights)
        if valid_flights and not trains_data:
            cheapest_flight = min(valid_flights, key=lambda f: f["price_numeric"])
            cost_entries.append(_CostEntry(
                price=cheapest_flight["price_numeric"] * max(1, travelers),
                is_estimated=bool(cheapest_flight.get("is_estimated", True)),
                currency=cheapest_flight.get("currency", "INR"),
            ))

    budget_eval: BudgetEvaluation = evaluate_budget_breakdown(
        items=cost_entries,
        max_budget_inr=max_budget_inr,
        price_getter=lambda x: x.price,
        is_estimated_getter=lambda x: x.is_estimated,
        currency_getter=lambda x: x.currency,
    )

    return {
        "budget_evaluation": budget_eval.model_dump(),
        "validated_data": collector,
    }


class OutputGateAgent(BaseChatAgent):
    """
    Deterministic Python Gate node inside GraphFlow.
    Runs run_output_gate() BEFORE SynthesisAgent so the final itinerary
    receives exact verified vs. estimated budget status and allowlisted URLs.
    """

    def __init__(
        self,
        collector: Dict[str, Any],
        max_budget_inr: Optional[int] = None,
        nights: int = 1,
        travelers: int = 1,
    ) -> None:
        super().__init__(
            name="OutputGateAgent",
            description="Deterministic Python validation gate for INR budgets, estimated vs verified tags, and URL allowlisting.",
        )
        self._collector = collector
        self._max_budget_inr = max_budget_inr
        self._nights = nights
        self._travelers = travelers
        self.last_gate_report: Optional[Dict[str, Any]] = None

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(
        self,
        messages: Sequence[BaseChatMessage],
        cancellation_token: CancellationToken,
    ) -> Response:
        report = run_output_gate(
            collector=self._collector,
            max_budget_inr=self._max_budget_inr,
            nights=self._nights,
            travelers=self._travelers,
        )
        self.last_gate_report = report
        summary = json.dumps(
            {"budget_evaluation": report["budget_evaluation"]},
            ensure_ascii=False,
        )
        return Response(
            chat_message=TextMessage(
                content=f"[OUTPUT_GATE_VALIDATED] {summary}",
                source=self.name,
            )
        )

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        self.last_gate_report = None


def build_planning_travel_graph(
    model_client: Any,
    budget: RequestBudget,
    collector: Dict[str, Any],
    max_budget_inr: Optional[int] = None,
    nights: int = 2,
    days: Optional[int] = None,
    travelers: int = 1,
    planning_client: Optional[Any] = None,
    travel_client: Optional[Any] = None,
    synthesis_client: Optional[Any] = None,
) -> GraphFlow:
    """
    Builds the tightened DiGraph:
      PlanningAgent (skeleton) -> TravelAgent (search-only tools) -> OutputGateAgent (Python gate) -> SynthesisAgent (final itinerary).
    """
    resolved_days = days if days is not None else (nights + 1)
    tools = build_travel_tool_closures(
        budget=budget,
        collector=collector,
        max_budget_inr=max_budget_inr,
    )

    planning_agent = AssistantAgent(
        name="PlanningAgent",
        model_client=planning_client or model_client,
        description="Creates a lightweight Odisha trip skeleton without inventing prices or schedules.",
        system_message=(
            "You are the Odisha Trip PlanningAgent. Output ONLY a compact JSON TripSkeleton with keys: "
            "origin, destination, days, nights, areas, transit_modes_needed, rag_focus_query. "
            f"Keep days={resolved_days} and nights={nights}. "
            "Do NOT invent prices, train numbers, hotel tariffs, or URLs."
        ),
    )

    travel_agent = AssistantAgent(
        name="TravelAgent",
        model_client=travel_client or model_client,
        tools=tools,
        max_tool_iterations=4,
        reflect_on_tool_use=True,
        description="Search-only travel researcher that calls RAG, train, flight, hotel, weather, and place tools.",
        system_message=(
            "You are the Odisha TravelAgent. You ONLY have read-only search tools. "
            "Never execute bookings or invent prices/URLs. "
            "1) Call search_rag_info for the destination's attractions and heritage. "
            "2) Call search_trains or search_flights if origin != destination. "
            "3) Call search_hotels for stays and get_weather for live conditions. "
            "4) Only call web_search_fallback if search_rag_info returned retained_count == 0. "
            "Summarize the raw tool findings concisely, keeping all verified INR tariffs, fares, timings, and URLs."
        ),
    )

    output_gate_agent = OutputGateAgent(
        collector=collector,
        max_budget_inr=max_budget_inr,
        nights=nights,
        travelers=travelers,
    )

    synthesis_agent = AssistantAgent(
        name="SynthesisAgent",
        model_client=synthesis_client or model_client,
        description="Synthesizes the final day-by-day Odisha itinerary strictly from validated tool outputs.",
        system_message=(
            "You are Utkala, the Odisha Tourism Itinerary Synthesizer. "
            f"Write a COMPLETE, well-structured {resolved_days}-Day / {nights}-Night itinerary using ONLY the facts, "
            "INR prices, timings, and allowlisted URLs returned by TravelAgent's tools and validated by OutputGateAgent. "
            f"You MUST include ALL days from Day 1 through Day {resolved_days} (each with Morning, Afternoon, and Evening plans). "
            f"For the cost breakdown, calculate hotel stays for {nights} night(s) and transit for {travelers} traveler(s), "
            "matching the OutputGateAgent budget_evaluation totals. "
            "Explicitly label benchmark tariffs/fares as 'estimated' rather than confirmed live inventory, "
            "and never invent any price, train number, or URL. "
            "Format cleanly using '### Day X: ...' headings and '- ' bullet points (do NOT use '*' bullets). "
            "Keep each bullet concise so all days fit cleanly, and remind the user to confirm before booking."
        ),
    )

    builder = DiGraphBuilder()
    builder.add_node(planning_agent)
    builder.add_node(travel_agent)
    builder.add_node(output_gate_agent)
    builder.add_node(synthesis_agent)
    builder.add_edge(planning_agent, travel_agent)
    builder.add_edge(travel_agent, output_gate_agent)
    builder.add_edge(output_gate_agent, synthesis_agent)
    builder.set_entry_point(planning_agent)
    graph = builder.build()

    return GraphFlow(
        participants=builder.get_participants(),
        graph=graph,
        termination_condition=MaxMessageTermination(max_messages=18),
    )


async def run_planning_travel_workflow(
    req: TripPlanRequest,
    user_query: Optional[str] = None,
    model_client: Optional[Any] = None,
    nights: Optional[int] = None,
    days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Executes the full tightened Stage 3 pipeline:
      1. Python Input Gate (validate_trip_inputs)
      2. Per-request isolated RequestBudget + tool closures
      3. GraphFlow (PlanningAgent -> TravelAgent -> OutputGateAgent -> SynthesisAgent)
      4. Deterministic Python Output Gate (verified vs. estimated INR + URL allowlist)
    """
    validated_req = validate_trip_inputs(req)
    if validated_req.check_in and validated_req.check_out:
        resolved_nights = (validated_req.check_out - validated_req.check_in).days
        resolved_days = resolved_nights + 1
    elif days is not None and nights is not None:
        resolved_days = max(1, min(days, 31))
        resolved_nights = max(1, min(nights, 30))
    elif days is not None:
        resolved_days = max(1, min(days, 31))
        resolved_nights = max(1, resolved_days - 1)
    else:
        resolved_nights = max(1, min(nights or 2, 30))
        resolved_days = resolved_nights + 1

    budget = RequestBudget(max_agent_turns=6, max_tool_calls=6, max_tavily_calls=2)
    collector: Dict[str, Any] = {}

    if model_client is not None:
        client = model_client
        planning_client = model_client
        travel_client = model_client
        synthesis_client = model_client
    else:
        # Per-agent token budgets reduce Groq TPM/429 risk while giving SynthesisAgent room for full multi-day plans
        planning_client = get_autogen_model_client(max_tokens_override=450)
        travel_client = get_autogen_model_client(max_tokens_override=800)
        synthesis_client = get_autogen_model_client(max_tokens_override=1800)
        client = synthesis_client

    flow = build_planning_travel_graph(
        model_client=client,
        budget=budget,
        collector=collector,
        max_budget_inr=validated_req.max_budget_inr,
        nights=resolved_nights,
        days=resolved_days,
        travelers=validated_req.travelers,
        planning_client=planning_client,
        travel_client=travel_client,
        synthesis_client=synthesis_client,
    )

    task_prompt = (
        f"Plan an Odisha trip.\n"
        f"Origin: {validated_req.origin}\n"
        f"Destination: {validated_req.destination}\n"
        f"Days: {resolved_days}\n"
        f"Nights: {resolved_nights}\n"
        f"Travelers: {validated_req.travelers}\n"
        f"Max Budget (INR): {validated_req.max_budget_inr or 'Flexible'}\n"
        f"Requirement: Include COMPLETE plans for all {resolved_days} days (Day 1 to Day {resolved_days}) with stay cost for {resolved_nights} night(s).\n"
        f"User Query: {user_query or f'Plan a {resolved_days}-day / {resolved_nights}-night trip from {validated_req.origin} to {validated_req.destination}'}"
    )

    try:
        result = await flow.run(task=task_prompt)
    except Exception as e:
        err_text = str(e)
        if model_client is None and (
            "429" in err_text
            or "413" in err_text
            or "ITPM" in err_text
            or "RateLimitError" in type(e).__name__
        ):
            collector.clear()
            budget = RequestBudget(max_agent_turns=6, max_tool_calls=6, max_tavily_calls=2)
            fb_planning = get_autogen_model_client(model_override="openai/gpt-oss-120b", max_tokens_override=450)
            fb_travel = get_autogen_model_client(model_override="openai/gpt-oss-120b", max_tokens_override=800)
            fb_synthesis = get_autogen_model_client(model_override="openai/gpt-oss-120b", max_tokens_override=1800)
            flow = build_planning_travel_graph(
                model_client=fb_synthesis,
                budget=budget,
                collector=collector,
                max_budget_inr=validated_req.max_budget_inr,
                nights=resolved_nights,
                days=resolved_days,
                travelers=validated_req.travelers,
                planning_client=fb_planning,
                travel_client=fb_travel,
                synthesis_client=fb_synthesis,
            )
            result = await flow.run(task=task_prompt)
        else:
            raise

    final_answer = ""
    # Prefer SynthesisAgent's final itinerary; never surface raw [OUTPUT_GATE_VALIDATED] JSON
    for msg in reversed(result.messages):
        source = getattr(msg, "source", "")
        content = getattr(msg, "content", None)
        if source == "SynthesisAgent" and isinstance(content, str) and content.strip():
            final_answer = content.strip()
            break

    if not final_answer:
        for msg in reversed(result.messages):
            content = getattr(msg, "content", None)
            if (
                isinstance(content, str)
                and content.strip()
                and not content.strip().startswith("[OUTPUT_GATE_VALIDATED]")
                and getattr(msg, "source", "") != "OutputGateAgent"
            ):
                final_answer = content.strip()
                break

    if not final_answer:
        raise RuntimeError("SynthesisAgent did not produce a final itinerary.")

    gate_report = run_output_gate(
        collector=collector,
        max_budget_inr=validated_req.max_budget_inr,
        nights=resolved_nights,
        travelers=validated_req.travelers,
    )

    rag_data = collector.get("rag") or {}
    weather_data = (collector.get("weather") or {}).get("weather")
    places_data = collector.get("places") or []

    return {
        "request": validated_req.model_dump(mode="json"),
        "answer": final_answer,
        "budget_evaluation": gate_report["budget_evaluation"],
        "tool_calls_used": budget.tool_calls_used,
        "tavily_calls_used": budget.tavily_calls_used,
        "sources": rag_data.get("sources", []),
        "weather": weather_data,
        "places": places_data,
        "validated_data": gate_report["validated_data"],
    }
