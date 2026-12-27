"""
Pydantic Schemas for Odisha Tourism AI Guide & Travel Concierge.
Provides structured validation for hotel recommendations, train options,
flight options, trip planning requests, and booking confirmation payloads.
"""

from datetime import date, datetime
import threading
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, PrivateAttr, model_validator


# -------------------------------------------------------------
# Hotel & Accommodations Schemas
# -------------------------------------------------------------

class RoomOption(BaseModel):
    """Specific room category within a hotel property."""
    room_type: str = Field(..., description="e.g. Standard AC, Deluxe Cottage, Luxury Swiss Glamping Tent")
    price_per_night: str = Field(..., description="e.g. ₹1,850/night, ₹6,500/night")
    price_numeric: int = Field(..., gt=0, description="Raw integer price in INR for sorting/filtering, e.g. 1850")
    currency: str = Field("INR", description="ISO currency code, normalized to INR")
    is_estimated: bool = Field(True, description="True for benchmark/estimated tariffs, False for live-verified quotes")
    occupancy: str = Field(..., description="e.g. 2 Adults, 1 Child")
    bed_type: str = Field("Queen Bed", description="e.g. King Bed, Twin Beds")
    amenities: List[str] = Field(default_factory=list, description="e.g. ['Complimentary Breakfast', 'Free Wi-Fi', '24/7 Room Service']")
    meal_plan: str = Field("Breakfast Included", description="e.g. Room Only, Breakfast Included, All Meals Included")
    cancellation_policy: str = Field("Free cancellation up to 48 hrs before check-in")
    availability_tag: str = Field("Available", description="Available / Filling Fast / Limited")


class HotelRecommendation(BaseModel):
    """Complete hotel property recommendation with curated rooms and booking actions."""
    hotel_id: str
    hotel_name: str
    property_type: str = Field(..., description="OTDC Panthanivas / Govt Eco-Retreat / Heritage Resort / Eco Camp")
    location_destination: str = Field(..., description="Destination name, e.g. Puri, Konark, Hirakud")
    rating: float = Field(..., ge=1.0, le=5.0, description="Guest rating e.g. 4.5")
    reviews_count: int = Field(..., description="Total verified reviews")
    distance_to_attraction: str = Field(..., description="e.g. 400m from Golden Beach, 1.2 km from Sun Temple")
    address: str
    phone: str = Field("+91-674-2430764", description="Official OTDC reservation helpdesk")
    image_url: str
    badges: List[str] = Field(default_factory=list, description="e.g. ['Govt. Certified', 'Best Value', 'Eco Friendly']")
    rooms: List[RoomOption]
    direct_booking_url: str


class HotelSearchResponse(BaseModel):
    """Wrapper response for hotel search by destination."""
    destination_id: str
    destination_name: str
    total_hotels: int
    hotels: List[HotelRecommendation]
    recommended_stay_tip: str


# -------------------------------------------------------------
# Railway & Train Ticket Booking Schemas
# -------------------------------------------------------------

class TrainClassFare(BaseModel):
    """Travel class fare and availability."""
    travel_class: str = Field(..., description="1A, 2A, 3A, CC, EC, SL, 2S")
    class_name: str = Field(..., description="e.g. AC 3 Tier, AC Chair Car, Sleeper")
    fare_estimate: str = Field(..., description="e.g. ₹385, ₹1,240")
    fare_numeric: int = Field(..., gt=0, description="Fare in INR, e.g. 385")
    currency: str = Field("INR", description="ISO currency code, normalized to INR")
    is_estimated: bool = Field(True, description="True for distance-estimated fares, False for live-verified fares")
    availability_status: str = Field("Available", description="e.g. Available (94 seats), RAC 12, WL 8")
    status_color: str = Field("green", description="green, orange, red")


class TrainRecommendation(BaseModel):
    """Curated train recommendation with optimal timing and fare breakdown."""
    train_number: str
    train_name: str
    train_type: str = Field(..., description="Vande Bharat Express / Superfast / Jan Shatabdi / Intercity")
    recommendation_badge: str = Field(..., description="Fastest Option / Best Morning Departure / Budget Sleeper")
    origin_station_name: str
    origin_station_code: str
    destination_station_name: str
    destination_station_code: str
    departure_time: str = Field(..., description="e.g. 06:15 AM")
    arrival_time: str = Field(..., description="e.g. 07:35 AM")
    duration: str = Field(..., description="e.g. 1h 20m")
    runs_on: List[str] = Field(default_factory=lambda: ["Daily"])
    classes: List[TrainClassFare]
    direct_booking_url: str
    irctc_url: str = "https://www.irctc.co.in/nget/train-search"


class TrainSearchResponse(BaseModel):
    """Wrapper response for train search between origin and destination."""
    origin_code: str
    origin_name: str
    destination_code: str
    destination_name: str
    total_trains: int
    trains: List[TrainRecommendation]
    travel_tip: str


# -------------------------------------------------------------
# Flight, Trip Planning & HITL Confirmation Schemas
# -------------------------------------------------------------

class FlightRecommendation(BaseModel):
    """Flight option into or within Odisha (primarily BBI, JRG, JPY, RRK)."""
    airline: str
    flight_number: str
    origin_code: str
    destination_code: str
    departure_time: str
    arrival_time: str
    duration: str
    price_numeric: int = Field(..., gt=0, description="Fare in INR")
    currency: str = Field("INR", description="ISO currency code, normalized to INR")
    is_estimated: bool = Field(True, description="True for benchmark estimates, False for live API fares")
    direct_booking_url: str


class TripPlanRequest(BaseModel):
    """Validated trip planning / travel search input."""
    origin: str = Field("Bhubaneswar", min_length=2, max_length=100)
    destination: str = Field(..., min_length=2, max_length=100)
    check_in: Optional[date] = None
    check_out: Optional[date] = None
    travelers: int = Field(1, ge=1, le=20)
    max_budget_inr: Optional[int] = Field(None, gt=0, le=5000000)

    @model_validator(mode="after")
    def validate_dates(self) -> "TripPlanRequest":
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


class PendingBookingConfirmation(BaseModel):
    """
    Human-in-the-Loop (HITL) confirmation payload returned before any
    state-changing reservation or payment call is executed.
    """
    confirmation_id: str
    booking_type: Literal["hotel", "train", "flight", "package"]
    provider_name: str
    item_summary: str
    origin: Optional[str] = None
    destination: str
    check_in: Optional[date] = None
    check_out: Optional[date] = None
    travelers: int = Field(1, ge=1, le=20)
    total_inr: int = Field(..., gt=0)
    currency: str = Field("INR")
    is_estimated: bool = Field(True)
    cancellation_policy: str = Field("Refer to provider terms before final payment.")
    expires_at: datetime
    requires_user_confirmation: bool = True


class RequestBudget(BaseModel):
    """Per-request isolated, thread-safe execution budget for multi-agent tool calls."""
    max_agent_turns: int = Field(6, ge=1, le=20)
    max_tool_calls: int = Field(6, ge=1, le=25)
    max_tavily_calls: int = Field(2, ge=0, le=5)
    agent_turns_used: int = 0
    tool_calls_used: int = 0
    tavily_calls_used: int = 0
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def can_call_tool(self) -> bool:
        with self._lock:
            return self.tool_calls_used < self.max_tool_calls

    def can_call_tavily(self) -> bool:
        with self._lock:
            return self.tavily_calls_used < self.max_tavily_calls and self.tool_calls_used < self.max_tool_calls

    def record_tool_call(self, is_tavily: bool = False) -> None:
        with self._lock:
            if self.tool_calls_used >= self.max_tool_calls:
                raise RuntimeError("Per-request tool call budget exceeded.")
            if is_tavily:
                if self.tavily_calls_used >= self.max_tavily_calls:
                    raise RuntimeError("Per-request Tavily search budget exceeded.")
                self.tavily_calls_used += 1
            self.tool_calls_used += 1


class BudgetEvaluation(BaseModel):
    """Output Gate budget summary keeping verified vs. estimated totals distinct."""
    verified_total_inr: int = Field(0, ge=0)
    estimated_total_inr: int = Field(0, ge=0)
    combined_total_inr: int = Field(0, ge=0)
    max_budget_inr: Optional[int] = Field(None, gt=0)
    currency: str = Field("INR")
    budget_status: Literal[
        "within_budget_verified",
        "within_budget_estimated",
        "over_budget",
        "no_budget_cap",
    ]
