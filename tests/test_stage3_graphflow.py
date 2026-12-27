"""
Stage 3 Unit Tests: Tightened GraphFlow (PlanningAgent -> TravelAgent -> Output Gate -> SynthesisAgent).
"""

import asyncio
import json
import threading
import unittest
from unittest.mock import patch

from autogen_core import FunctionCall
from autogen_core.models import CreateResult, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient

from src.agents import (
    build_travel_tool_closures,
    run_output_gate,
    run_planning_travel_workflow,
)
from src.schemas import RequestBudget, TripPlanRequest
from src.validators import evaluate_budget_breakdown


class TestStage3GraphFlow(unittest.TestCase):
    def test_input_gate_blocks_non_odisha_before_agents(self):
        req = TripPlanRequest(origin="Delhi", destination="Goa", travelers=2)
        with self.assertRaises(ValueError):
            asyncio.run(run_planning_travel_workflow(req, model_client=object()))

    def test_request_budget_thread_safe_closures(self):
        b1 = RequestBudget(max_tool_calls=4, max_tavily_calls=1)
        b2 = RequestBudget(max_tool_calls=4, max_tavily_calls=1)
        c1 = {}
        c2 = {}

        tools1 = {fn.__name__: fn for fn in build_travel_tool_closures(b1, c1)}
        tools2 = {fn.__name__: fn for fn in build_travel_tool_closures(b2, c2)}

        def run_t1():
            tools1["search_trains"]("Puri", "Bhubaneswar")
            tools1["search_hotels"]("Puri")

        t = threading.Thread(target=run_t1)
        t.start()
        t.join()

        self.assertEqual(b1.tool_calls_used, 2)
        self.assertEqual(b2.tool_calls_used, 0)
        self.assertIn("trains", c1)
        self.assertNotIn("trains", c2)
        tools2["search_places"]("Distance to Puri")
        self.assertEqual(b2.tool_calls_used, 1)

    def test_output_gate_separates_verified_vs_estimated_and_filters_urls(self):
        collector = {
            "hotels": {
                "total_hotels": 2,
                "hotels": [
                    {
                        "hotel_name": "OTDC Panthanivas Puri",
                        "direct_booking_url": "https://www.bookodisha.com/",
                        "rooms": [{"price_numeric": 2850, "is_estimated": True, "currency": "INR"}],
                    },
                    {
                        "hotel_name": "Fake Phishing Hotel",
                        "direct_booking_url": "https://evil.example.com/steal",
                        "rooms": [{"price_numeric": 500, "is_estimated": False, "currency": "INR"}],
                    },
                ],
            },
            "trains": {
                "total_trains": 1,
                "trains": [
                    {
                        "train_number": "20835",
                        "direct_booking_url": "https://www.confirmtkt.com/train-running-status/20835",
                        "classes": [{"fare_numeric": 180, "is_estimated": True, "currency": "INR"}],
                    }
                ],
            },
        }

        report = run_output_gate(collector, max_budget_inr=10000, nights=2, travelers=2)
        be = report["budget_evaluation"]
        # 2850 * 2 (nights) + 180 * 2 (travelers) = 6060 estimated, 0 verified -> must NOT claim within_budget_verified
        self.assertEqual(be["estimated_total_inr"], 6060)
        self.assertEqual(be["verified_total_inr"], 0)
        self.assertEqual(be["budget_status"], "within_budget_estimated")
        # Phishing URL must be stripped
        self.assertEqual(report["validated_data"]["hotels"]["total_hotels"], 1)
        self.assertEqual(report["validated_data"]["hotels"]["hotels"][0]["hotel_name"], "OTDC Panthanivas Puri")

        # Pure live-verified items within budget -> within_budget_verified
        live_eval = evaluate_budget_breakdown(
            items=[{"p": 2000, "est": False}, {"p": 500, "est": False}],
            max_budget_inr=3000,
            price_getter=lambda x: x["p"],
            is_estimated_getter=lambda x: x["est"],
        )
        self.assertEqual(live_eval.budget_status, "within_budget_verified")

        # Over budget -> over_budget
        over_eval = evaluate_budget_breakdown(
            items=[{"p": 4000, "est": True}],
            max_budget_inr=3000,
            price_getter=lambda x: x["p"],
            is_estimated_getter=lambda x: x["est"],
        )
        self.assertEqual(over_eval.budget_status, "over_budget")

    def test_graphflow_end_to_end_planning_travel_synthesis(self):
        from src.retrieve import get_retriever

        sample_vec = get_retriever().embeddings[0]
        skeleton_json = json.dumps({
            "origin": "Kolkata",
            "destination": "Puri",
            "nights": 2,
            "areas": ["Jagannath Temple", "Golden Beach"],
            "transit_modes_needed": ["train", "hotel"],
            "rag_focus_query": "Puri Jagannath Temple attractions",
        })

        # Replay responses:
        # 1. PlanningAgent -> TripSkeleton
        # 2. TravelAgent -> FunctionCall search_rag_info + search_trains + search_hotels
        # 3. TravelAgent (reflect_on_tool_use) -> Summary of tool results
        # 4. SynthesisAgent -> Final validated itinerary
        replay_client = ReplayChatCompletionClient(
            [
                CreateResult(
                    finish_reason="stop",
                    content=skeleton_json,
                    usage=RequestUsage(prompt_tokens=10, completion_tokens=20),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="function_calls",
                    content=[
                        FunctionCall(
                            id="call_1",
                            name="search_rag_info",
                            arguments=json.dumps({"query": "Puri Jagannath Temple"}),
                        ),
                        FunctionCall(
                            id="call_2",
                            name="search_trains",
                            arguments=json.dumps({"destination": "Puri", "origin_city": "Kolkata"}),
                        ),
                        FunctionCall(
                            id="call_3",
                            name="search_hotels",
                            arguments=json.dumps({"destination": "Puri"}),
                        ),
                    ],
                    usage=RequestUsage(prompt_tokens=15, completion_tokens=25),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="stop",
                    content="Retrieved Puri heritage chunks, Kolkata-to-Puri trains, and OTDC Panthanivas Puri stays.",
                    usage=RequestUsage(prompt_tokens=20, completion_tokens=15),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="stop",
                    content="Day 1: Arrive in Puri via Howrah-Puri express (estimated fare). Check in at OTDC Panthanivas Puri (estimated tariff).",
                    usage=RequestUsage(prompt_tokens=25, completion_tokens=30),
                    cached=False,
                ),
            ],
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown",
                "structured_output": True,
            },
        )

        req = TripPlanRequest(origin="Kolkata", destination="Puri", travelers=2, max_budget_inr=15000)
        with patch("src.retrieve.get_embedding", return_value=sample_vec):
            result = asyncio.run(run_planning_travel_workflow(req, model_client=replay_client))

        self.assertIn("OTDC Panthanivas Puri", result["answer"])
        self.assertEqual(result["tool_calls_used"], 3)
        self.assertEqual(result["tavily_calls_used"], 0)
        self.assertGreater(len(result["sources"]), 0)
        self.assertEqual(result["budget_evaluation"]["budget_status"], "within_budget_estimated")

    def test_graphflow_flights_and_tavily_fallback_when_rag_empty(self):
        import os

        skeleton_json = json.dumps({
            "origin": "Delhi",
            "destination": "Sambalpur",
            "nights": 2,
            "areas": ["Hirakud Dam", "Samaleswari Temple"],
            "transit_modes_needed": ["flight", "hotel"],
            "rag_focus_query": "Sambalpur 2026 festival dates",
        })

        replay_client = ReplayChatCompletionClient(
            [
                CreateResult(
                    finish_reason="stop",
                    content=skeleton_json,
                    usage=RequestUsage(prompt_tokens=10, completion_tokens=20),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="function_calls",
                    content=[
                        FunctionCall(
                            id="call_rag_0",
                            name="search_rag_info",
                            arguments=json.dumps({"query": "Sambalpur 2026 festival dates"}),
                        ),
                        FunctionCall(
                            id="call_flt",
                            name="search_flights",
                            arguments=json.dumps({"origin_city": "Delhi", "destination": "Sambalpur"}),
                        ),
                        FunctionCall(
                            id="call_tav",
                            name="web_search_fallback",
                            arguments=json.dumps({"query": "Sambalpur Sital Sasthi 2026 dates"}),
                        ),
                    ],
                    usage=RequestUsage(prompt_tokens=15, completion_tokens=25),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="stop",
                    content="RAG returned 0 chunks; fetched Delhi->JRG flights and ran Tavily fallback.",
                    usage=RequestUsage(prompt_tokens=20, completion_tokens=15),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="stop",
                    content="Day 1: Fly Delhi to Jharsuguda (JRG, estimated fare) and drive to Sambalpur.",
                    usage=RequestUsage(prompt_tokens=25, completion_tokens=30),
                    cached=False,
                ),
            ],
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown",
                "structured_output": True,
            },
        )

        req = TripPlanRequest(origin="Delhi", destination="Sambalpur", travelers=2, max_budget_inr=20000)
        with patch("src.tools.travel_tools.retrieve_relevant_chunks", return_value=[]), \
             patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
            result = asyncio.run(run_planning_travel_workflow(req, model_client=replay_client))

        self.assertIn("Jharsuguda", result["answer"])
        self.assertFalse(result["answer"].startswith("[OUTPUT_GATE_VALIDATED]"))
        self.assertEqual(result["tool_calls_used"], 3)
        self.assertEqual(result["tavily_calls_used"], 1)
        self.assertEqual(result["validated_data"]["flights"]["destination_code"], "JRG")
        # 5200 * 2 travelers = 10400 <= 20000 -> within_budget_estimated
        self.assertEqual(result["budget_evaluation"]["estimated_total_inr"], 10400)
        self.assertEqual(result["budget_evaluation"]["budget_status"], "within_budget_estimated")

    def test_graphflow_multi_step_tool_calls_still_reach_synthesis_agent(self):
        from src.retrieve import get_retriever

        sample_vec = get_retriever().embeddings[0]
        skeleton_json = json.dumps({
            "origin": "Bhubaneswar",
            "destination": "Puri",
            "nights": 2,
            "areas": ["Jagannath Temple", "Konark"],
            "transit_modes_needed": ["train", "hotel"],
            "rag_focus_query": "Puri itinerary",
        })

        # Multi-iteration tool calls (>10 total messages) to ensure MaxMessageTermination(18) lets SynthesisAgent run
        replay_client = ReplayChatCompletionClient(
            [
                CreateResult(finish_reason="stop", content=skeleton_json, usage=RequestUsage(10, 10), cached=False),
                CreateResult(
                    finish_reason="function_calls",
                    content=[FunctionCall(id="c1", name="search_rag_info", arguments=json.dumps({"query": "Puri"}))],
                    usage=RequestUsage(10, 10),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="function_calls",
                    content=[FunctionCall(id="c2", name="search_trains", arguments=json.dumps({"destination": "Puri", "origin_city": "Bhubaneswar"}))],
                    usage=RequestUsage(10, 10),
                    cached=False,
                ),
                CreateResult(
                    finish_reason="function_calls",
                    content=[FunctionCall(id="c3", name="search_hotels", arguments=json.dumps({"destination": "Puri"}))],
                    usage=RequestUsage(10, 10),
                    cached=False,
                ),
                CreateResult(finish_reason="stop", content="All tools finished.", usage=RequestUsage(10, 10), cached=False),
                CreateResult(finish_reason="stop", content="Day 1: Puri itinerary ready.", usage=RequestUsage(10, 10), cached=False),
            ],
            model_info={"vision": False, "function_calling": True, "json_output": True, "family": "unknown", "structured_output": True},
        )

        req = TripPlanRequest(origin="Bhubaneswar", destination="Puri", travelers=1)
        with patch("src.retrieve.get_embedding", return_value=sample_vec):
            result = asyncio.run(run_planning_travel_workflow(req, model_client=replay_client))

        self.assertEqual(result["answer"], "Day 1: Puri itinerary ready.")
        self.assertFalse(result["answer"].startswith("[OUTPUT_GATE_VALIDATED]"))


if __name__ == "__main__":
    unittest.main()
