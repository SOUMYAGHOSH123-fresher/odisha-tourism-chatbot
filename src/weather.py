"""
Live Weather Service Module for Odisha Tourism Chatbot.

Integrates with Open-Meteo API (100% free, open, requires zero API keys)
to fetch real-time temperature, humidity, wind, weather conditions,
and forecasts for any city, landmark, or district across Odisha.
"""

from typing import Dict, Any, Optional, Tuple
import re
import urllib.request
import urllib.parse
import json
from datetime import datetime

# WMO Weather Interpretation Codes (WW)
WMO_WEATHER_MAP = {
    0: ("Clear Sky", "☀️"),
    1: ("Mainly Clear", "🌤️"),
    2: ("Partly Cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Depositing Rime Fog", "🌫️"),
    51: ("Light Drizzle", "🌦️"),
    53: ("Moderate Drizzle", "🌦️"),
    55: ("Dense Drizzle", "🌧️"),
    61: ("Slight Rain", "🌦️"),
    63: ("Moderate Rain", "🌧️"),
    65: ("Heavy Rain", "🌧️"),
    66: ("Freezing Rain", "🌧️"),
    67: ("Heavy Freezing Rain", "🌧️"),
    71: ("Slight Snow Fall", "❄️"),
    73: ("Moderate Snow Fall", "❄️"),
    75: ("Heavy Snow Fall", "❄️"),
    80: ("Slight Rain Showers", "🌦️"),
    81: ("Moderate Rain Showers", "🌧️"),
    82: ("Violent Rain Showers", "⛈️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with Slight Hail", "⛈️"),
    99: ("Thunderstorm with Heavy Hail", "⛈️"),
}

# Weather intent regex
WEATHER_INTENT_PATTERN = re.compile(
    r"\b(weather|temperature|temp|climate|forecast|raining|rainy|rainfall|humidity|sunny|cloudy|cold|hot|windy|storm)\b",
    re.IGNORECASE
)


def get_weather_condition(code: int) -> Tuple[str, str]:
    """Returns human-readable weather description and emoji icon for a WMO weather code."""
    return WMO_WEATHER_MAP.get(code, ("Fair", "🌤️"))


def is_weather_query(query: str) -> bool:
    """Detects whether a user query is asking about weather, temperature, or climate."""
    if not query:
        return False
    return bool(WEATHER_INTENT_PATTERN.search(query))


def resolve_weather_location(query: str) -> Tuple[str, float, float]:
    """
    Extracts the target location for weather from query.
    Uses existing dynamic geocoding in src.places or defaults to Bhubaneswar (Odisha capital).
    """
    clean_q = re.sub(r"[^\w\s]", "", query).strip()

    # Common location patterns in query (e.g. "weather in Puri", "temperature of Sambalpur")
    match = re.search(r"\b(?:in|of|at|for|near|around)\s+([A-Za-z\s]+?)(?:\s+(?:today|now|tomorrow|weather|temp|right now))?$", clean_q, re.IGNORECASE)
    candidate_name = match.group(1).strip() if match else None

    if candidate_name and candidate_name.lower() not in ("odisha", "orissa", "the state", "here", "the place", "there"):
        from src.places import resolve_place
        place_data = resolve_place(candidate_name)
        if place_data and "latitude" in place_data and "longitude" in place_data:
            return place_data.get("name", candidate_name.title()), float(place_data["latitude"]), float(place_data["longitude"])

    # Check for direct place mentions in query using places module
    from src.places import detect_places_in_text
    places = detect_places_in_text(clean_q)
    if places:
        first = places[0]
        return first.get("name", "Odisha"), float(first.get("latitude", 20.2961)), float(first.get("longitude", 85.8245))

    # Default to State Capital Bhubaneswar
    return "Bhubaneswar (Odisha Capital)", 20.2961, 85.8245


def fetch_live_weather(lat: float, lon: float, location_name: str) -> Optional[Dict[str, Any]]:
    """
    Fetches live weather and daily min/max forecast from Open-Meteo API.
    Zero API key required, 100% free and open.
    """
    endpoint = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat:.4f}&longitude={lon:.4f}&"
        f"current=temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m&"
        f"daily=temperature_2m_max,temperature_2m_min&timezone=Asia%2FKolkata"
    )

    headers = {"User-Agent": "OdishaTourismAssistant/1.0"}
    req = urllib.request.Request(endpoint, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode())

            current = data.get("current", {})
            daily = data.get("daily", {})

            w_code = current.get("weather_code", 0)
            cond_desc, cond_icon = get_weather_condition(w_code)

            temp = current.get("temperature_2m", 26.0)
            feels_like = current.get("apparent_temperature", temp)
            humidity = current.get("relative_humidity_2m", 65)
            precip = current.get("precipitation", 0.0)
            wind = current.get("wind_speed_10m", 10.0)

            t_max_list = daily.get("temperature_2m_max", [])
            t_min_list = daily.get("temperature_2m_min", [])

            t_max = t_max_list[0] if t_max_list else round(temp + 3, 1)
            t_min = t_min_list[0] if t_min_list else round(temp - 4, 1)

            return {
                "location": location_name,
                "latitude": lat,
                "longitude": lon,
                "temperature": round(float(temp), 1),
                "feels_like": round(float(feels_like), 1),
                "condition": cond_desc,
                "icon": cond_icon,
                "humidity": int(humidity),
                "precipitation": round(float(precip), 1),
                "wind_speed": round(float(wind), 1),
                "temp_min": round(float(t_min), 1),
                "temp_max": round(float(t_max), 1),
                "timestamp": current.get("time", datetime.now().strftime("%Y-%m-%dT%H:%M")),
                "source": "Open-Meteo Real-Time Weather Service"
            }
    except Exception as e:
        print(f"[Weather Notice] Open-Meteo live query skipped: {e}")
        return None


def get_weather_context(query: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Evaluates user query. If weather intent is present, fetches live data and
    returns formatted text prompt context and structured data for UI cards.
    """
    if not is_weather_query(query):
        return None, None

    location_name, lat, lon = resolve_weather_location(query)
    weather_data = fetch_live_weather(lat, lon, location_name)

    if not weather_data:
        # Fallback seasonal climate context when network/offline
        now = datetime.now()
        month = now.strftime("%B")
        context_str = (
            f"[WEATHER NOTICE for {location_name}]: Live weather sensor connection is currently offline, "
            f"but in {month}, Odisha generally experiences pleasant tropical temperatures averaging 20°C to 28°C "
            f"with low rainfall, which is part of the peak tourist season."
        )
        return context_str, None

    context_str = (
        f"[LIVE REAL-TIME WEATHER INFORMATION FOR {weather_data['location'].upper()}]:\n"
        f"- Current Temperature: {weather_data['temperature']}°C (Feels like: {weather_data['feels_like']}°C)\n"
        f"- Condition: {weather_data['condition']} {weather_data['icon']}\n"
        f"- Relative Humidity: {weather_data['humidity']}%\n"
        f"- Precipitation / Rainfall: {weather_data['precipitation']} mm\n"
        f"- Wind Speed: {weather_data['wind_speed']} km/h\n"
        f"- Today's Forecast: Minimum {weather_data['temp_min']}°C / Maximum {weather_data['temp_max']}°C\n"
        f"INSTRUCTION: Use these live real-time weather figures directly to answer the user's weather question accurately, "
        f"and offer brief helpful tourist tips (e.g. clothing, time of day for sightseeing, beach/outdoor safety)."
    )

    return context_str, weather_data
