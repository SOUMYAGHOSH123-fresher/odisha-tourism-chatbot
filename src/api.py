"""
FastAPI Backend for Odisha Tourism Chatbot.

Provides endpoints for:
- Chat answering with context budgeting and source citations.
- Retrieval inspection (debug drawer).
- PDF Dry-Run evaluation without saving to vector DB.
- Knowledge base statistics.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Literal
from datetime import date, datetime, timedelta, timezone
import os
import sys
import shutil
import threading
import time
import urllib.request
import json
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from dotenv import load_dotenv

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.retrieve import inspect_retrieval, retrieve_relevant_chunks, build_budgeted_context
from src.chat import ask_chatbot
from src.extract import extract_text_from_pdf
from src.chunk import chunk_text
from src.places import (
    get_all_places,
    resolve_place,
    detect_places_in_text,
    fetch_wikipedia_image_bytes,
    lookup_place_dynamic
)
from src.schemas import HotelSearchResponse, PendingBookingConfirmation, TrainSearchResponse
from src.hotels import get_hotel_recommendations
from src.trains import get_train_recommendations
from src.validators import is_odisha_destination, validate_price_entry
from src.agents import route_chat_request
from src.db import (
    authenticate_user,
    create_session,
    create_user,
    get_booking,
    get_db_backend,
    get_session_user,
    get_telemetry_summary,
    init_db,
    list_bookings,
    record_telemetry,
    revoke_session,
    save_itinerary,
    save_pending_booking,
    update_booking_status,
)

load_dotenv()
init_db()

SESSION_COOKIE_NAME = "odisha_session"

app = FastAPI(title="Odisha Tourism AI Guide API", version="1.0.0")

# Enable CORS for local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
STATIC_DIR = ROOT_DIR / "static"
TEMPLATES_DIR = ROOT_DIR / "templates"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = Field(None, max_length=30)
    top_k: int = Field(5, ge=1, le=20)
    max_context_chars: int = Field(8000, ge=500, le=24000)
    user_lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    user_lon: Optional[float] = Field(None, ge=-180.0, le=180.0)


class InspectRequest(BaseModel):
    query: str
    top_k: int = 5


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = TEMPLATES_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    with open(index_file, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/places", response_class=HTMLResponse)
async def serve_places_page():
    """Serves the dedicated Odisha Destination & Location Explorer page."""
    places_file = TEMPLATES_DIR / "places.html"
    if not places_file.exists():
        raise HTTPException(status_code=404, detail="places.html not found")
    with open(places_file, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/places/all")
def get_places_all_endpoint():
    """Returns all curated Odisha tourist places with coordinates, images, and highlights."""
    return get_all_places()


@app.get("/api/places/search")
def search_place_endpoint(query: str):
    """Resolves a place name or landmark to rich GPS coordinates and image metadata."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    place = resolve_place(query)
    if not place:
        return JSONResponse(status_code=404, content={"message": f"Place '{query}' not found."})
    return place


@app.get("/api/places/live-image")
def live_image_endpoint(title: str, fallback: str = "bhubaneswar"):
    """
    Live Dynamic Wikipedia Image Proxy:
    Streams verified image bytes from Wikipedia/Wikimedia with zero 403 Forbidden errors.
    Falls back gracefully to local static photos if offline.
    """
    img_bytes, media_type = fetch_wikipedia_image_bytes(title, fallback)
    return Response(
        content=img_bytes,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"}
    )


@app.get("/api/places/lookup")
def lookup_place_endpoint(query: str):
    """
    Dynamic Destination & Geocoding Lookup:
    Resolves any place or landmark in Odisha via curated registry or dynamic Wikipedia geocoding.
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return lookup_place_dynamic(query)


@app.get("/api/weather")
def get_weather_api_endpoint(place: str = "Bhubaneswar"):
    """
    Live Weather & Forecast API:
    Fetches real-time temperature, condition, humidity, and forecast from Open-Meteo.
    """
    from src.weather import resolve_weather_location, fetch_live_weather
    loc_name, lat, lon = resolve_weather_location(place)
    weather = fetch_live_weather(lat, lon, loc_name)
    if not weather:
        return JSONResponse(status_code=503, content={"error": "Weather service temporarily unavailable."})
    return weather


@app.get("/api/recommendations/hotels", response_model=HotelSearchResponse)
def get_hotels_endpoint(destination: str = "puri"):
    """
    Travel Concierge Hotel Recommendation API:
    Returns validated, curated room categories, tariffs, amenities, and booking links.
    """
    if not destination.strip():
        raise HTTPException(status_code=400, detail="Destination cannot be empty.")
    return get_hotel_recommendations(destination)


@app.get("/api/recommendations/trains", response_model=TrainSearchResponse)
def get_trains_endpoint(destination_code: str = "PURI", origin_city: Optional[str] = None):
    """
    Travel Concierge Train Ticket Recommendation API:
    Returns curated fast trains, sleeper options, fare breakdowns, and direct seat booking links.
    """
    if not destination_code.strip():
        raise HTTPException(status_code=400, detail="Destination station code cannot be empty.")
    return get_train_recommendations(destination_code=destination_code, origin_city=origin_city)


def require_admin(request: Request) -> Dict[str, Any]:
    """Enforces superuser/admin role on sensitive KB, dry-run, inspection, and metrics endpoints."""
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    if not user:
        raise HTTPException(status_code=401, detail="Admin sign-in required.")
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Superuser (admin) access required for this feature.")
    return user


@app.get("/api/stats")
async def get_stats(request: Request):
    """Returns overview metrics; internal PDF names & chunk counts are restricted to admin users."""
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    is_admin = bool(user and user.get("role") == "admin")
    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    if not is_admin:
        return {
            "status": "ready",
            "restricted": True,
            "model_in_use": model_name,
            "provider": "Groq LPU Acceleration + FastEmbed Vector Search",
        }

    store_path = ROOT_DIR / "data/processed/vector_store.npz"
    if not store_path.exists():
        return {
            "status": "empty",
            "total_chunks": 0,
            "total_tables": 0,
            "documents": [],
            "document_details": [],
            "model_in_use": os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            "provider": "Groq LPU Acceleration + FastEmbed Vector Search"
        }

    import numpy as np
    data = np.load(store_path, allow_pickle=True)
    chunks = data["chunks"]

    doc_chunk_counts = {}
    total_tables = 0
    for c in chunks:
        if isinstance(c, dict):
            meta = c.get("metadata", {})
            src = meta.get("source_file") or meta.get("document_title") or "Unknown Document"
            doc_chunk_counts[src] = doc_chunk_counts.get(src, 0) + 1
            if meta.get("has_table"):
                total_tables += 1
            elif "|---" in c.get("text", "") or "[Table Data]" in c.get("text", ""):
                total_tables += 1
        elif isinstance(c, str):
            src = "Odisha Tourism Policy 2022.pdf" if "Tourism Policy" in c else "Document"
            doc_chunk_counts[src] = doc_chunk_counts.get(src, 0) + 1
            if "|---" in c or "[Table Data]" in c:
                total_tables += 1

    doc_details = [
        {"name": name, "chunks": count}
        for name, count in doc_chunk_counts.items()
    ]

    return {
        "status": "ready",
        "total_chunks": len(chunks),
        "total_tables": total_tables,
        "documents": list(doc_chunk_counts.keys()),
        "document_details": doc_details,
        "model_in_use": os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        "provider": "Groq LPU Acceleration + FastEmbed Vector Search"
    }


@app.get("/api/places/reverse-geocode")
def reverse_geocode_endpoint(lat: float, lon: float):
    """Reverse-geocodes user GPS coordinates to an origin city name via OpenStreetMap Nominatim."""
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}&zoom=10&addressdetails=1"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "OdishaTourismAI/1.0 (https://odishatourism.gov.in)"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            addr = data.get("address") or {}
            city = addr.get("city") or addr.get("town") or addr.get("state_district") or addr.get("county") or addr.get("state") or ""
            return {"lat": lat, "lon": lon, "city": city, "state": addr.get("state", ""), "display_name": data.get("display_name", "")}
    except Exception as e:
        return JSONResponse(status_code=503, content={"city": "", "error": f"Reverse geocoding unavailable: {e}"})


@app.get("/api/metrics")
def get_metrics_endpoint(request: Request, limit: int = 50):
    """Admin-only observability endpoint: latency, token usage, fallback rate, and DB backend."""
    require_admin(request)
    return get_telemetry_summary(limit=max(1, min(limit, 200)))


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest, request: Request):
    """Processes user query through the hybrid Router -> RAG / GraphFlow pipeline."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    started = time.monotonic()
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    user_id = user["id"] if user else None

    try:
        response = await route_chat_request(
            query=req.query,
            top_k=req.top_k,
            max_context_chars=req.max_context_chars,
            chat_history=req.history,
            user_lat=req.user_lat,
            user_lon=req.user_lon,
        )
        latency_ms = int((time.monotonic() - started) * 1000)
        if isinstance(response, dict):
            mode = response.get("agent_mode", "")
            fallback_used = bool(response.get("graphflow_fallback"))
            try:
                record_telemetry(
                    query=req.query,
                    route="trip_plan" if (mode == "graphflow" or fallback_used) else mode,
                    agent_mode=mode,
                    model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
                    latency_ms=latency_ms,
                    fallback_used=fallback_used,
                    error_message=response.get("fallback_reason", ""),
                )
                if mode == "graphflow":
                    ts = response.get("trip_summary") or {}
                    be = response.get("budget_evaluation") or {}
                    itin_id = save_itinerary(
                        query=req.query,
                        origin=ts.get("origin"),
                        destination=ts.get("destination"),
                        days=ts.get("days"),
                        nights=ts.get("nights"),
                        travelers=ts.get("travelers"),
                        total_inr=be.get("combined_total_inr"),
                        plan_payload={"answer": response.get("answer", ""), "budget_evaluation": be, "trip_summary": ts},
                        user_id=user_id,
                    )
                    response["itinerary_id"] = itin_id
            except Exception as db_err:
                print(f"[DB Notice] Telemetry/itinerary persist skipped ({db_err}).")
        return response
    except Exception as e:
        err_msg = str(e)
        err_type = type(e).__name__
        lower_err = err_msg.lower()
        try:
            record_telemetry(
                query=req.query,
                route="error",
                agent_mode="error",
                model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
                latency_ms=int((time.monotonic() - started) * 1000),
                fallback_used=False,
                error_message=err_msg,
            )
        except Exception:
            pass

        if "429" in err_msg or "RateLimitError" in err_type or "rate limit" in lower_err:
            return JSONResponse(
                status_code=429,
                content={
                    "error": err_msg,
                    "message": "AI service is temporarily busy (Groq rate limit reached). Please wait a few seconds and try again.",
                },
            )
        if "401" in err_msg or "AuthenticationError" in err_type or "api key" in lower_err:
            return JSONResponse(
                status_code=401,
                content={
                    "error": err_msg,
                    "message": "AI API key is missing or invalid. Please check GROQ_API_KEY in your .env file.",
                },
            )
        if "timeout" in lower_err or "connection" in lower_err or "APIConnectionError" in err_type or "APITimeoutError" in err_type:
            return JSONResponse(
                status_code=503,
                content={
                    "error": err_msg,
                    "message": "Could not connect to the AI service (network or timeout issue). Please try again shortly.",
                },
            )
        if "404" in err_msg or "NotFoundError" in err_type or "model" in lower_err and "not exist" in lower_err:
            return JSONResponse(
                status_code=502,
                content={
                    "error": err_msg,
                    "message": "The configured AI model is unavailable. Please check GROQ_MODEL in your .env file.",
                },
            )
        return JSONResponse(
            status_code=500,
            content={
                "error": err_msg,
                "message": "Unable to process your request right now. Please try again in a moment.",
            },
        )


# -------------------------------------------------------------
# Authentication Endpoints (PostgreSQL / SQLite Session Cookie)
# -------------------------------------------------------------
class AuthRegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=150)
    name: str = Field(..., min_length=2, max_length=100)
    password: str = Field(..., min_length=6, max_length=128)


class AuthLoginRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=150)
    password: str = Field(..., min_length=1, max_length=128)


@app.post("/api/auth/register")
def auth_register_endpoint(req: AuthRegisterRequest):
    try:
        user = create_user(req.email, req.name, req.password)
    except Exception:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    sess = create_session(user["id"])
    resp = JSONResponse({"user": user, "db_backend": get_db_backend()})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sess["session_id"],
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )
    return resp


@app.post("/api/auth/login")
def auth_login_endpoint(req: AuthLoginRequest):
    user = authenticate_user(req.email, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    sess = create_session(user["id"])
    resp = JSONResponse({"user": user, "db_backend": get_db_backend()})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sess["session_id"],
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )
    return resp


@app.post("/api/auth/logout")
def auth_logout_endpoint(request: Request):
    revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
    resp = JSONResponse({"status": "logged_out"})
    resp.delete_cookie(SESSION_COOKIE_NAME)
    return resp


@app.get("/api/auth/me")
def auth_me_endpoint(request: Request):
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    return {"authenticated": user is not None, "user": user, "db_backend": get_db_backend()}


# -------------------------------------------------------------
# Human-in-the-Loop (HITL) Booking Confirmation Endpoints
# (100% DB-backed via PostgreSQL / SQLite for multi-worker safety)
# -------------------------------------------------------------
class BookingPrepareRequest(BaseModel):
    booking_type: Literal["hotel", "train", "flight", "package"]
    provider_name: str = Field(..., min_length=2, max_length=150)
    item_summary: str = Field(..., min_length=2, max_length=250)
    origin: Optional[str] = None
    destination: str = Field(..., min_length=2, max_length=100)
    check_in: Optional[date] = None
    check_out: Optional[date] = None
    travelers: int = Field(1, ge=1, le=20)
    total_inr: int
    currency: str = "INR"
    is_estimated: bool = True
    cancellation_policy: str = "Refer to provider terms before final payment."

    @model_validator(mode="after")
    def validate_booking_dates(self) -> "BookingPrepareRequest":
        today = date.today()
        if self.check_in is not None and self.check_in < today:
            raise ValueError("check_in date cannot be in the past.")
        if self.check_out is not None:
            if self.check_in is None:
                raise ValueError("check_in is required when check_out is provided.")
            if self.check_out <= self.check_in:
                raise ValueError("check_out must be after check_in.")
            if (self.check_out - self.check_in).days > 30:
                raise ValueError("Stay duration cannot exceed 30 nights.")
        return self


class BookingConfirmRequest(BaseModel):
    confirmation_id: str
    user_confirmed: bool = False


@app.post("/api/bookings/prepare", response_model=PendingBookingConfirmation)
def prepare_booking_endpoint(req: BookingPrepareRequest, request: Request):
    """Creates a persistent HITL confirmation record (PostgreSQL/SQLite) before any real booking."""
    if not is_odisha_destination(req.destination):
        raise HTTPException(status_code=400, detail="Booking destination must be within Odisha.")
    try:
        validate_price_entry(req.total_inr, req.currency)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    user_id = user["id"] if user else None
    conf_id = f"conf_{uuid.uuid4().hex[:12]}"
    pending = PendingBookingConfirmation(
        confirmation_id=conf_id,
        booking_type=req.booking_type,
        provider_name=req.provider_name,
        item_summary=req.item_summary,
        origin=req.origin,
        destination=req.destination,
        check_in=req.check_in,
        check_out=req.check_out,
        travelers=req.travelers,
        total_inr=req.total_inr,
        currency="INR",
        is_estimated=req.is_estimated,
        cancellation_policy=req.cancellation_policy,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=15),
        requires_user_confirmation=True,
    )
    save_pending_booking(pending.model_dump(), user_id=user_id)
    return pending


@app.post("/api/bookings/confirm")
def confirm_booking_endpoint(req: BookingConfirmRequest, request: Request):
    """Executes final booking confirmation ONLY when user is authenticated, user_confirmed=True, and DB record is pending & unexpired."""
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in before confirming a booking.")

    if not req.user_confirmed:
        raise HTTPException(status_code=400, detail="Explicit user_confirmed=True is required.")

    record = get_booking(req.confirmation_id)
    if not record or record.get("status") != "pending_confirmation":
        raise HTTPException(status_code=404, detail="Confirmation ID not found or already used.")

    expires_at = datetime.fromisoformat(record["expires_at"])
    if datetime.now(timezone.utc) > expires_at:
        update_booking_status(req.confirmation_id, "expired")
        raise HTTPException(status_code=410, detail="Confirmation token expired. Please re-prepare.")

    update_booking_status(req.confirmation_id, "confirmed", user_id=user["id"])

    return {
        "status": "confirmed",
        "confirmation_id": record["confirmation_id"],
        "user_id": user["id"],
        "booking_type": record["booking_type"],
        "provider_name": record["provider_name"],
        "destination": record["destination"],
        "total_inr": record["total_inr"],
        "currency": record["currency"],
        "is_estimated": bool(record["is_estimated"]),
        "message": "User confirmation verified and persisted. Proceed with provider checkout.",
    }


@app.get("/api/bookings")
def list_bookings_endpoint(request: Request, limit: int = 20):
    """Returns persisted booking confirmations (scoped to logged-in user if authenticated)."""
    user = get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    user_id = user["id"] if user else None
    return {"db_backend": get_db_backend(), "bookings": list_bookings(user_id=user_id, limit=max(1, min(limit, 50)))}


@app.post("/api/inspect")
def inspect_endpoint(req: InspectRequest, request: Request):
    """Admin-only retrieval inspector returning candidate chunks, scores, and RETAINED / DROPPED statuses."""
    require_admin(request)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        report = inspect_retrieval(req.query, top_k=req.top_k)
        return report
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "message": "Failed to inspect retrieval."}
        )


@app.post("/api/dry-run")
def dry_run_endpoint(request: Request, file: UploadFile = File(...)):
    """
    Admin-only Dry-Run Mode: Extracts and chunks an uploaded PDF, returning full evaluation
    metrics and all chunk cards for interactive inspection WITHOUT saving anything
    to the vector database.
    """
    require_admin(request)
    import uuid
    import re

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are supported.")

    safe_id = uuid.uuid4().hex[:8]
    temp_path = ROOT_DIR / "data/raw" / f"temp_{safe_id}.pdf"
    temp_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Extract up to 12 pages for rapid interactive chunk inspection
        extracted_text = extract_text_from_pdf(temp_path, max_pages=12)
        if not extracted_text or not extracted_text.strip():
            return JSONResponse(
                status_code=400,
                content={"detail": "The uploaded PDF contains no extractable text. It may be scanned or image-only."}
            )

        raw_chunks = chunk_text(extracted_text, target_words=250, overlap_sentences=1)

        chunks_data = []
        current_page = 1
        for idx, c in enumerate(raw_chunks, 1):
            pages = [int(p) for p in re.findall(r'\[Page\s+(\d+)\]', c)]
            if pages:
                current_page = pages[-1]
            chunk_pages = pages if pages else [current_page]

            has_tbl = '[Table Data]' in c or bool(re.search(r'\|\s*[-:]{2,}\s*\|', c))
            wc = len(c.split())
            cc = len(c)

            # Quality categorization
            if wc < 30 and not has_tbl:
                status = "BROKEN_SHORT"
                is_broken = True
            elif wc < 100 and not has_tbl:
                status = "SHORT"
                is_broken = False
            elif wc > 450:
                status = "OVERSIZED"
                is_broken = False
            else:
                status = "OPTIMAL"
                is_broken = False

            # Detect likely section / topic
            heading_match = re.search(r'([A-Z\s,–\-]{4,}):', c)
            detected_heading = heading_match.group(1).strip() if heading_match else "General Text"

            chunks_data.append({
                "chunk_id": f"chunk_{idx:03d}",
                "index": idx,
                "page_numbers": chunk_pages,
                "word_count": wc,
                "char_count": cc,
                "has_table": has_tbl,
                "section_heading": detected_heading,
                "status": status,
                "is_broken": is_broken,
                "preview": c[:260] + ("..." if len(c) > 260 else ""),
                "full_text": c
            })

        total_words = sum(c["word_count"] for c in chunks_data)
        broken_count = sum(1 for c in chunks_data if c["is_broken"])
        tbl_count = sum(1 for c in chunks_data if c["has_table"])
        optimal_count = sum(1 for c in chunks_data if c["status"] == "OPTIMAL")

        summary = {
            "total_chunks": len(chunks_data),
            "total_words": total_words,
            "total_extracted_chars": len(extracted_text),
            "avg_words_per_chunk": round(total_words / max(1, len(chunks_data)), 1),
            "broken_chunks_count": broken_count,
            "table_chunks_count": tbl_count,
            "optimal_chunks_count": optimal_count,
            "database_status": "IN-MEMORY ONLY (Vector DB Untouched)",
        }

        return {
            "status": "dry_run_success",
            "file_name": file.filename,
            "summary": summary,
            "chunks": chunks_data,
            "message": "Dry-Run evaluation complete. Chunks are held in memory for inspection and NOT written to the vector database."
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Failed to extract PDF: {str(e)}"}
        )
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@app.post("/api/commit-pdf")
def commit_pdf_endpoint(request: Request, file: UploadFile = File(...)):
    """
    Admin-only Step 2: Commit / Index Mode.
    Permanently extracts, chunks, generates dense vector embeddings,
    and appends the PDF into vector_store.npz.
    """
    require_admin(request)
    import uuid
    import re

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are supported.")

    clean_filename = re.sub(r'[^\w\.\-\s]', '_', file.filename).strip()
    dest_path = ROOT_DIR / "data/raw" / clean_filename
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Extract full text and tables
        extracted_text = extract_text_from_pdf(dest_path)
        if not extracted_text or not extracted_text.strip():
            return JSONResponse(
                status_code=400,
                content={"detail": "The uploaded PDF contains no extractable text. It may be scanned or image-only."}
            )

        raw_chunks = chunk_text(extracted_text, target_words=250, overlap_sentences=1)
        if not raw_chunks:
            return JSONResponse(
                status_code=400,
                content={"detail": "No valid chunks could be created from this document."}
            )

        file_slug = Path(clean_filename).stem.replace(" ", "_")
        chunks_to_commit = []
        current_page = 1

        for idx, c in enumerate(raw_chunks, 1):
            pages = [int(p) for p in re.findall(r'\[Page\s+(\d+)\]', c)]
            if pages:
                current_page = pages[-1]
            chunk_pages = pages if pages else [current_page]

            has_tbl = '[Table Data]' in c or bool(re.search(r'\|\s*[-:]{2,}\s*\|', c))
            heading_match = re.search(r'([A-Z\s,–\-]{4,}):', c)
            detected_heading = heading_match.group(1).strip() if heading_match else "General"

            chunks_to_commit.append({
                "chunk_id": f"{file_slug}_c{idx:03d}",
                "text": c,
                "metadata": {
                    "source_file": clean_filename,
                    "document_title": Path(clean_filename).stem.replace("_", " "),
                    "section_heading": detected_heading,
                    "page_numbers": chunk_pages,
                    "has_table": has_tbl,
                    "word_count": len(c.split()),
                    "char_count": len(c)
                }
            })

        from src.embeddings import commit_to_vector_store
        from src.retrieve import reload_retriever

        commit_result = commit_to_vector_store(chunks_to_commit, append=True)
        # Hot-reload retriever in memory so chatbot immediately retrieves from it
        reload_retriever()

        return {
            "status": "success",
            "file_name": clean_filename,
            "new_chunks_indexed": commit_result["new_indexed"],
            "total_chunks_in_db": commit_result["total_indexed"],
            "message": f"Successfully indexed {commit_result['new_indexed']} new chunks into the Vector DB! Total active chunks: {commit_result['total_indexed']}."
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Failed to commit PDF to vector database: {str(e)}"}
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    print(f"Starting Odisha Tourism Chatbot Server on http://127.0.0.1:{port} ...")
    uvicorn.run("src.api:app", host="0.0.0.0", port=port, reload=False)
