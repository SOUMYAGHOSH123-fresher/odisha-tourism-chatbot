"""
Stage 5 Unit Tests: Hybrid RAG + Live Freshness Validation (Tavily + TTL Cache).
"""

import io
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.agents.router import needs_live_freshness
from src.api import app
from src.chat import ask_chatbot
from src.schemas import RequestBudget
from src.tools.tavily_search import (
    clear_tavily_cache,
    format_tavily_context,
    tool_tavily_search,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestStage5Freshness(unittest.TestCase):
    def setUp(self):
        clear_tavily_cache()

    def test_needs_live_freshness_triggers_correctly(self):
        strong_chunks = [{"chunk_id": "c1", "score": 0.68, "text": "Konark Sun Temple..."}]
        weak_chunks = [{"chunk_id": "c2", "score": 0.36, "text": "Minor mention..."}]

        # Timeless heritage with strong PDF match -> skip Tavily
        self.assertFalse(needs_live_freshness("Tell me about Konark Sun Temple", strong_chunks))

        # Empty or weak PDF match -> trigger Tavily
        self.assertTrue(needs_live_freshness("Some obscure Odisha town", []))
        self.assertTrue(needs_live_freshness("Some obscure Odisha town", weak_chunks))

        # Freshness/policy/road/food queries -> trigger Tavily even with strong PDF match
        self.assertTrue(needs_live_freshness("What is the latest Odisha tourism policy?", strong_chunks))
        self.assertTrue(needs_live_freshness("New expressway road to Rourkela", strong_chunks))
        self.assertTrue(needs_live_freshness("Odisha food festival 2026", strong_chunks))

    def test_tavily_ttl_cache_and_formatter(self):
        fake_resp = {
            "answer": "Odisha updated eco-tourism and road connectivity initiatives.",
            "results": [
                {
                    "title": "Odisha Tourism Official",
                    "url": "https://odishatourism.gov.in/updates",
                    "content": "New coastal highway and eco-retreat camps expanded.",
                }
            ],
        }
        b1 = RequestBudget(max_tavily_calls=1)
        b2 = RequestBudget(max_tavily_calls=1)

        with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-test-key"}, clear=False), \
             patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_resp)) as mock_open:
            r1 = tool_tavily_search("latest Odisha tourism policy", budget=b1)
            r2 = tool_tavily_search("latest Odisha tourism policy", budget=b2)

        self.assertEqual(r1["status"], "ok")
        self.assertFalse(r1["cached"])
        self.assertTrue(r2["cached"])
        self.assertEqual(mock_open.call_count, 1)

        formatted = format_tavily_context(r1)
        self.assertIn("[LIVE REAL-TIME WEB & POLICY UPDATES", formatted)
        self.assertIn("https://odishatourism.gov.in/updates", formatted)

    def test_ask_chatbot_with_extra_context_avoids_old_refusal(self):
        with patch("src.weather.fetch_live_weather", return_value=None), \
             patch("src.chat.generate_answer", return_value=("Updated Odisha policy details.", None)) as mock_gen:
            res = ask_chatbot(
                query="What is the latest Odisha policy?",
                pre_retrieved_chunks=[],
                extra_context="[LIVE REAL-TIME WEB & POLICY UPDATES]: New 2026 eco-tourism incentives.",
            )
        self.assertEqual(res["answer"], "Updated Odisha policy details.")
        mock_gen.assert_called_once()

    def test_api_chat_hybrid_fresh_mode(self):
        client = TestClient(app)
        sample_chunks = [
            {
                "rank": 1,
                "chunk_id": "policy_c1",
                "score": 0.62,
                "metadata": {"source_file": "Odisha Tourism Policy 2022.pdf", "page_numbers": [1]},
                "text": "Odisha Tourism Policy baseline incentives.",
            }
        ]
        fake_tavily = {
            "status": "ok",
            "query": "latest Odisha tourism policy",
            "answer": "Recent 2026 eco-tourism and highway upgrades.",
            "results": [
                {
                    "title": "Odisha Tourism Updates",
                    "url": "https://odishatourism.gov.in/policy",
                    "source_url": "https://odishatourism.gov.in/policy",
                    "content": "Expanded eco-retreats and Biju Expressway connectivity.",
                }
            ],
        }

        with patch("src.agents.router.retrieve_relevant_chunks", return_value=sample_chunks), \
             patch("src.agents.router.tool_tavily_search", return_value=fake_tavily), \
             patch("src.weather.fetch_live_weather", return_value=None), \
             patch("src.chat.generate_answer", return_value=("Combined baseline + latest 2026 policy update.", None)):
            resp = client.post("/api/chat", json={"query": "What is the latest Odisha tourism policy?"})

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["agent_mode"], "rag_hybrid_fresh")
        self.assertTrue(data["live_web_used"])
        self.assertEqual(len(data["sources"]), 1)
        self.assertIn("2026", data["answer"])

    def test_broad_sector_query_suppresses_unwanted_place_cards_but_triggers_freshness(self):
        client = TestClient(app)
        sample_chunks = [
            {
                "rank": 1,
                "chunk_id": "sector_c1",
                "score": 0.65,
                "metadata": {"source_file": "Odisha Tourism Policy 2022.pdf", "page_numbers": [2]},
                "text": "Odisha tourism sector growth and eco-tourism.",
            }
        ]
        fake_tavily = {
            "status": "ok",
            "query": "tell me about the odisha tourism sector how it improved",
            "answer": "Odisha expanded eco-retreats, sports tourism, and coastal highways.",
            "results": [
                {
                    "title": "Odisha Tourism Growth",
                    "url": "https://odishatourism.gov.in/growth",
                    "source_url": "https://odishatourism.gov.in/growth",
                    "content": "Recent tourist footfall and infrastructure improvements.",
                }
            ],
        }
        answer_with_examples = (
            "Odisha's tourism sector has grown via the Golden Triangle (Puri, Konark, Bhubaneswar) "
            "and new eco-retreats and sports infrastructure."
        )

        with patch("src.agents.router.retrieve_relevant_chunks", return_value=sample_chunks), \
             patch("src.agents.router.tool_tavily_search", return_value=fake_tavily), \
             patch("src.weather.fetch_live_weather", return_value=None), \
             patch("src.chat.generate_answer", return_value=(answer_with_examples, None)):
            resp = client.post("/api/chat", json={"query": "tell me about the odisha tourism sector how it improved"})

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["agent_mode"], "rag_hybrid_fresh")
        self.assertTrue(data["live_web_used"])
        # Broad sector query must NOT attach Bhubaneswar/Puri/Konark booking cards
        self.assertEqual(data["places"], [])


if __name__ == "__main__":
    unittest.main()
