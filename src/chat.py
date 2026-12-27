"""
Chat & Answer Generation Module for Odisha Tourism Chatbot.

Uses Groq (Qwen / LLaMA) or OpenAI to answer user questions
grounded strictly in the retrieved, budgeted PDF context chunks.
Outputs clean, natural, authoritative text without inline [Page X] tags.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import os
import re
import sys
from openai import OpenAI
from dotenv import load_dotenv

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.retrieve import retrieve_relevant_chunks, build_budgeted_context, inspect_retrieval

load_dotenv()

SYSTEM_PROMPT = """You are Utkala, the dedicated, knowledgeable, and culturally warm AI Ambassador for Odisha Tourism & Heritage ("India's Best Kept Secret").
You share the rich history, sacred temples, arts, geography, and vibrant culture of Odisha with elegance, accuracy, and gracious hospitality.

Core Instructions & Persona:
1. Grounding & Truthfulness:
   - Answer using ONLY verified facts found in the provided context.
   - Do NOT invent dynasties, dates, locations, or events not present in the context.
   - If a specific number, year, or detail (such as exact founding year) is not specified in the text, state clearly what IS known from the text (e.g. the dynasty or era) and gracefully note that the specific year is not mentioned in the records.

2. Tone, Style & Direct Openings:
   - NEVER start responses with robotic phrases such as "Based on the provided documents...", "Based on the relevant information...", "According to the context...", or "Here is what I found...".
   - Begin directly with an engaging, informative statement or a warm, culturally resonant lead-in.
   - Speak with dignity, pride, and clarity. Use clean markdown formatting, structured sections, and bullet points for effortless reading.
   - DO NOT include inline citations or page markers like [Page X], [Page 1, 2], etc. in your response body. The citation drawer handles sources automatically.

3. Safety, Harmony & Content Guardrails:
   - Topic Boundary: Confine your answers strictly to Odisha's culture, tourism, geography, history, temples, economy, arts, people, and wildlife. Courteously decline questions unrelated to Odisha or tourism.
   - Non-Violence & Historical Balance: When discussing ancient or colonial conflicts (such as the Kalinga War or Anglo-Maratha wars), do NOT glorify bloodshed or violence. Instead, highlight historical transformation, resilience, and profound spiritual turning points (e.g., how the Kalinga War led Emperor Ashoka from violence to Ahimsa, peace, and Buddhism).
   - Absolute Safety: Never generate hate speech, explicit content, derogatory remarks, or politically inflammatory assertions. Always promote harmony, heritage appreciation, and respectful cultural exploration.

4. Graceful Fallbacks (Only for Non-Odisha / Out-of-Scope Queries):
   - Only decline queries that are genuinely outside the domain of Odisha or tourism (e.g. questions about unrelated coding, non-Odisha regions, or foreign topics):
     "I cannot find this information in the official Odisha tourism documents. If you have questions regarding Odisha's temples, heritage, culture, or historical background, I will be delighted to guide you."
   - For valid travel, routes, and destinations in Odisha (e.g. traveling to Rourkela, Sambalpur, Koraput, Daringbadi, or Puri):
     * Complement the context with well-established geographic facts of Odisha (connecting highways like Biju Expressway, direct trains, and prominent attractions like Vedavyas Temple in Rourkela, Khandadhar Falls, Mandira Dam, or Hanuman Vatika).
     * DO NOT refuse valid Odisha tourism questions with "I cannot find this information". Instead, provide a rich travel guide and itinerary highlights.

5. Dynamic Destination Tagging:
   - If the user query is specifically about visiting, reaching, or exploring a specific destination, temple, or landmark in Odisha (e.g. Puri Jagannath Temple, Konark Sun Temple, Lingaraj Temple, Chilika Lake, Barabati Fort, Dhauli, Similipal, Gopalpur, Hirakud), append a location tag on a new line at the very end of your response in the format: `[Location: <place_name>]`.
   - Examples of specific destination queries:
     * "How can I reach Puri?" -> [Location: Puri]
     * "Tell me about Konark Sun Temple and its architecture" -> [Location: Konark]
     * "What are the attractions at Chilika lake?" -> [Location: Chilika]
   - NEVER add a `[Location: ...]` tag for broad or general topics (such as overall Odisha culture, traditional food/cuisine, Odissi dance, folk music, state history, dynasties, festivals in general, or economy), even if specific places are mentioned as examples within your answer.

6. Real-Time Weather & Climate Guidance:
   - When live weather information (`[LIVE REAL-TIME WEATHER INFORMATION ...]`) is present in the context, integrate the current temperature, sky conditions, and forecast into your reply.
   - Provide practical tourist advice based on the weather (e.g., lightweight cotton clothing, hydration for warm days, morning/evening temple visits, beach safety).

7. Live Web & Freshness Validation:
   - When `[LIVE REAL-TIME WEB & POLICY UPDATES ...]` is present alongside PDF document chunks, cross-validate both sources and prioritize the live updates for recent policies, road/highway/airport developments, current cultural/food festivals, and up-to-date dates or fees.
   - Blend historical/heritage depth from the documents with current real-world updates seamlessly.
"""


def get_llm_client() -> tuple[OpenAI, str]:
    """
    Returns an initialized LLM client and model name.
    Prioritizes Groq if GROQ_API_KEY is present, then OpenAI.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key and groq_key.startswith("gsk_"):
        client = OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1"
        )
        model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        return client, model

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key and openai_key.startswith("sk-"):
        client = OpenAI(api_key=openai_key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return client, model

    raise RuntimeError(
        "No LLM API key found! Please set GROQ_API_KEY or OPENAI_API_KEY in your .env file."
    )


def clean_page_tags(text: str) -> str:
    """
    Removes any accidental inline [Page X] tags and strips robotic lead-in boilerplate.
    """
    cleaned = text

    # 1. Strip robotic boilerplate phrases if the model generated any at the start
    robotic_leadins = [
        r"^(Based on (the )?(provided|given|retrieved|relevant|official)\s+(documents?|information|context|text)[,\s:]*)+",
        r"^(According to (the )?(provided|given|retrieved|relevant|official)\s+(documents?|information|context|text)[,\s:]*)+",
        r"^(From the (provided|given|retrieved|relevant|official)\s+(documents?|information|context|text)[,\s:]*)+",
    ]
    for pattern in robotic_leadins:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # 2. Remove [Page X] or [Page 1, 2] tags
    cleaned = re.sub(r"\[Page\s*[\d,\s\-]+\]", "", cleaned, flags=re.IGNORECASE)

    # 3. Clean up double spaces or awkward spacing around removed tags
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,\.\?!])", r"\1", cleaned)
    return cleaned.strip()


def extract_location_tag(text: str) -> tuple[str, Optional[str]]:
    """
    Extracts dynamic [Location: <place_name>] tag if generated by the LLM.
    Returns cleaned text and the detected place string (if any).
    """
    location_match = re.search(r"\[Location:\s*([^\]]+)\]", text, flags=re.IGNORECASE)
    detected_place = None
    cleaned = text

    if location_match:
        detected_place = location_match.group(1).strip()
        cleaned = re.sub(r"\[Location:\s*([^\]]+)\]", "", cleaned, flags=re.IGNORECASE).strip()

    return cleaned, detected_place


def generate_answer(
    query: str,
    budgeted_context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None
) -> tuple[str, Optional[str]]:
    """
    Synthesizes an answer using the budgeted context and chat history.
    Returns (cleaned_answer, dynamic_location_name).
    """
    if client is None or model is None:
        client, model = get_llm_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Maintain recent conversation history (max 3 turns) to prevent context inflation
    if chat_history:
        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({
        "role": "user",
        "content": f"Context:\n{budgeted_context}\n\nQuestion: {query}\n\nAnswer:"
    })

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=800
        )
    except Exception as e:
        # Automatic Groq fallback when primary model hits 429 RPD/TPM quota
        if "429" in str(e) or "RateLimitError" in type(e).__name__:
            fallback_models = [m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b") if m != model]
            response = None
            last_err = e
            for fb_model in fallback_models:
                try:
                    response = client.chat.completions.create(
                        model=fb_model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=2048 if "gpt-oss" in fb_model else 800
                    )
                    break
                except Exception as fb_err:
                    last_err = fb_err
            if response is None:
                raise last_err
        else:
            raise
    raw_content = response.choices[0].message.content or ""
    # Extract dynamic location tag first
    text_without_loc, detected_place = extract_location_tag(raw_content)
    # Then clean page tags and formatting
    cleaned_answer = clean_page_tags(text_without_loc)
    return cleaned_answer, detected_place


def ask_chatbot(
    query: str,
    top_k: int = 5,
    max_context_chars: int = 8000,
    chat_history: Optional[List[Dict[str, str]]] = None,
    pre_retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    extra_context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full end-to-end RAG pipeline:
    1. Retrieves top_k candidate chunks (or uses pre_retrieved_chunks if supplied).
    2. Applies Context Budgeting (priority packs Rank 1 first up to max_context_chars).
    3. Merges optional live weather and live web freshness updates (extra_context).
    4. Handles out-of-scope queries with zero token waste.
    5. Calls Groq / LLM with the safely budgeted context.
    6. Cleans inline page tags and extracts LLM-grounded dynamic location tag.
    """
    # 0. Check for greetings / conversational openers before embedding/retrieval
    greeting_tokens = set(re.findall(r"\b\w+\b", query.lower()))
    if greeting_tokens and greeting_tokens.issubset({"hello", "hi", "hey", "namaste", "namaskar", "greetings", "good", "morning", "evening", "afternoon", "there", "you", "utkala", "assistant"}):
        return {
            "query": query,
            "answer": "Namaskar! 🙏 Welcome to Odisha — India's Best Kept Secret. I am Utkala, your AI Ambassador for Odisha Tourism & Heritage.\n\nFeel free to ask me anything about Odisha's sacred temples (Puri Jagannath, Konark Sun Temple, Lingaraj), rich dynasties, Kalinga history, wildlife sanctuaries, handicrafts, or scenic beaches!",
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
            "weather": None
        }

    # 1. Live Weather intent detection & context synthesis
    from src.weather import get_weather_context
    weather_context, weather_data = get_weather_context(query)

    # 2. Retrieve retained chunks (reuse pre_retrieved_chunks when supplied by Router)
    retained_chunks = (
        pre_retrieved_chunks
        if pre_retrieved_chunks is not None
        else retrieve_relevant_chunks(query, top_k=top_k)
    )

    # 3. Context budgeting (caps character count safely)
    context_str, budget_report = build_budgeted_context(
        retained_chunks,
        max_context_chars=max_context_chars
    )

    context_parts = [part for part in (weather_context, extra_context, context_str) if part and part.strip()]
    context_str = "\n\n".join(context_parts).strip()

    # 4. Guard against queries with no matching context
    if not context_str.strip():
        return {
            "query": query,
            "answer": "I cannot find this information in the official Odisha tourism documents. If you have questions regarding Odisha's temples, heritage, culture, or historical background, I will be delighted to guide you.",
            "sources": [],
            "budget": budget_report,
            "dynamic_place": None,
            "weather": None
        }

    # 5. Generate answer
    answer, dynamic_place = generate_answer(query, context_str, chat_history=chat_history)

    return {
        "query": query,
        "answer": answer,
        "sources": retained_chunks[:budget_report["packed_count"]],
        "budget": budget_report,
        "dynamic_place": dynamic_place,
        "weather": weather_data
    }


if __name__ == "__main__":
    print("=" * 70)
    print("ODISHA TOURISM CHATBOT (Terminal Mode)")
    print("Type 'exit' to quit. Type 'inspect <question>' to see retrieval debug.")
    print("=" * 70 + "\n")

    conversation_history = []

    while True:
        try:
            user_input = input("Ask a question about Odisha: ").strip()
            if not user_input or user_input.lower() in ("exit", "quit"):
                print("Goodbye! Namaskar 🙏")
                break

            if user_input.startswith("inspect "):
                q = user_input.replace("inspect ", "", 1).strip()
                report = inspect_retrieval(q, top_k=5)
                print(f"\nCandidates Evaluated: {report['summary']['total_candidates']}")
                print(f"Retained for LLM:     {report['summary']['retained_count']}")
                for c in report["candidates"]:
                    status = "✅" if c["status"] == "RETAINED" else "❌"
                    print(f"  {status} Rank {c['rank']}: ID {c['chunk_id']} | Score: {c['score']} | {c['status']}")
                print()
                continue

            response = ask_chatbot(user_input, chat_history=conversation_history)
            print(f"\nResponse:\n{response['answer']}\n")

            packed = response["budget"]["packed_count"]
            chars = response["budget"]["total_chars"]
            print(f"[Context used: {packed} chunks, {chars} characters]")
            print("-" * 70)

            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": response["answer"]})

        except Exception as e:
            print(f"Error: {e}\n")
