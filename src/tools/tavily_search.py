"""
Tavily Live Web Fallback & Freshness Tool for Odisha Tourism Multi-Agent System.

Invoked ONLY as a fallback when RAGAgent has insufficient context or
current-year live facts/policies/roads/culture updates are requested.
Includes a thread-safe TTL cache and is strictly capped by RequestBudget.max_tavily_calls.
"""

from datetime import datetime
import json
import os
import threading
import time
from typing import Any, Dict, List, Tuple, Optional
import urllib.request

from src.schemas import RequestBudget
from src.validators import is_url_allowed

TAVILY_SEARCH_ENDPOINT = "https://api.tavily.com/search"
_TAVILY_CACHE_LOCK = threading.Lock()
_TAVILY_CACHE: Dict[Tuple[str, int], Tuple[Dict[str, Any], float]] = {}
_TAVILY_CACHE_TTL_SECONDS = 21600.0  # 6 hours


def clear_tavily_cache() -> None:
    """Clears the in-memory Tavily TTL cache (useful in tests)."""
    with _TAVILY_CACHE_LOCK:
        _TAVILY_CACHE.clear()


def tool_tavily_search(
    query: str,
    budget: RequestBudget,
    max_results: int = 3,
    timeout: float = 6.0,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Executes a budget-capped, TTL-cached Tavily web search scoped to Odisha tourism.
    Returns structured results or a graceful status when TAVILY_API_KEY is unset/offline.
    """
    budget.record_tool_call(is_tavily=True)

    capped_results = max(1, min(max_results, 5))
    cache_key = (query.strip().lower(), capped_results)

    if use_cache:
        now = time.monotonic()
        with _TAVILY_CACHE_LOCK:
            cached = _TAVILY_CACHE.get(cache_key)
            if cached is not None and (now - cached[1]) < _TAVILY_CACHE_TTL_SECONDS:
                return dict(cached[0], cached=True)

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "unconfigured",
            "query": query,
            "results": [],
            "message": "TAVILY_API_KEY is not configured; skipping live web fallback.",
        }

    payload = {
        "api_key": api_key,
        "query": f"{query} Odisha tourism",
        "search_depth": "basic",
        "max_results": capped_results,
        "include_answer": True,
    }

    req = urllib.request.Request(
        TAVILY_SEARCH_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_results = data.get("results", [])
            cleaned_results: List[Dict[str, Any]] = []
            for item in raw_results:
                url = item.get("url", "")
                cleaned_results.append({
                    "title": item.get("title", ""),
                    "url": url if is_url_allowed(url) else "",
                    "source_url": url,
                    "content": (item.get("content", "") or "")[:600],
                })
            result = {
                "status": "ok",
                "query": query,
                "answer": data.get("answer", ""),
                "results": cleaned_results,
                "cached": False,
            }
            if use_cache:
                with _TAVILY_CACHE_LOCK:
                    _TAVILY_CACHE[cache_key] = (result, time.monotonic())
            return result
    except Exception as e:
        return {
            "status": "error",
            "query": query,
            "results": [],
            "message": f"Tavily web fallback failed: {e}",
        }


def format_tavily_context(tavily_res: Optional[Dict[str, Any]]) -> str:
    """
    Formats Tavily search results into a timestamped prompt block so the LLM
    can validate and enrich older PDF chunks with current real-world updates.
    """
    if not tavily_res or tavily_res.get("status") != "ok":
        return ""

    today_label = datetime.now().strftime("%B %Y")
    lines = [f"[LIVE REAL-TIME WEB & POLICY UPDATES ({today_label})]:"]
    if tavily_res.get("answer"):
        lines.append(f"Summary: {tavily_res['answer']}")

    for idx, item in enumerate(tavily_res.get("results", []), 1):
        title = item.get("title", "Web Source")
        content = item.get("content", "")
        src = item.get("url") or item.get("source_url") or ""
        if content:
            lines.append(f"- [{idx}] {title}: {content}" + (f" ({src})" if src else ""))

    if len(lines) == 1:
        return ""
    return "\n".join(lines)
