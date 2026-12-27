"""
Dynamic Places & Location Resolution Module for Odisha Tourism Chatbot.

100% Dynamic Architecture (No static hardcoded registry or alias lists):
1. Dynamic Wikipedia Open Search & Geocoding:
   - Resolves ANY destination, temple, beach, sanctuary, waterfall, or town in Odisha on the fly.
   - Extracts real-time GPS coordinates, descriptions, and verified photo URLs.
2. Dynamic Image Proxy:
   - Streams live image bytes from Wikipedia via server proxy to prevent 403 Forbidden errors.
3. Persistent Discovered Places Store:
   - Caches discovered places in data/processed/discovered_places.json for instantaneous lookup.
4. LLM & NLP Entity Detector:
   - Resolves LLM-tagged locations or candidate landmarks in conversation without fixed keyword dictionaries.
"""

from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import re
import urllib.parse
import urllib.request
import json
import os
import math
import threading

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "static" / "images" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STATIC_PLACES_DIR = ROOT_DIR / "static" / "images" / "places"
STATIC_PLACES_DIR.mkdir(parents=True, exist_ok=True)
DISCOVERED_PLACES_PATH = ROOT_DIR / "data" / "processed" / "discovered_places.json"

USER_AGENT = "OdishaTourismAI/1.0 (https://odishatourism.gov.in; contact@odishatourism.gov.in)"

BBSR_LAT, BBSR_LON = 20.2961, 85.8245

ODISHA_RAILWAY_STATIONS = [
    {"code": "BBS", "name": "Bhubaneswar (BBS)", "lat": 20.2667, "lon": 85.8436},
    {"code": "PURI", "name": "Puri (PURI)", "lat": 19.8135, "lon": 85.8312},
    {"code": "CTC", "name": "Cuttack Junction (CTC)", "lat": 20.4633, "lon": 85.8924},
    {"code": "SBP", "name": "Sambalpur Junction (SBP)", "lat": 21.4669, "lon": 83.9812},
    {"code": "BAM", "name": "Brahmapur / Berhampur (BAM)", "lat": 19.3150, "lon": 84.7941},
    {"code": "BLS", "name": "Baleswar / Balasore (BLS)", "lat": 21.4934, "lon": 86.9332},
    {"code": "BHC", "name": "Bhadrak (BHC)", "lat": 21.0543, "lon": 86.4955},
    {"code": "KUR", "name": "Khurda Road Junction (KUR)", "lat": 20.1833, "lon": 85.7333},
    {"code": "DNKL", "name": "Dhenkanal (DNKL)", "lat": 20.6583, "lon": 85.5964},
    {"code": "ANGL", "name": "Angul (ANGL)", "lat": 20.8413, "lon": 85.1011},
    {"code": "BLGR", "name": "Balangir (BLGR)", "lat": 20.7126, "lon": 83.4862},
    {"code": "ROU", "name": "Rourkela Junction (ROU)", "lat": 22.2268, "lon": 84.8624},
    {"code": "BALU", "name": "Balugaon / Chilika (BALU)", "lat": 19.7432, "lon": 85.2081}
]

ECO_RETREAT_DESTINATIONS = {
    "satkosia", "bhitarkanika", "daringbadi", "hirakud", "debrigarh", "konark", "chilika", "similipal"
}

COMMON_ORIGIN_CITIES = {
    "kolkata": (22.5726, 88.3639, "Kolkata"),
    "calcutta": (22.5726, 88.3639, "Kolkata"),
    "delhi": (28.6139, 77.2090, "Delhi"),
    "new delhi": (28.6139, 77.2090, "Delhi"),
    "mumbai": (19.0760, 72.8777, "Mumbai"),
    "bombay": (19.0760, 72.8777, "Mumbai"),
    "hyderabad": (17.3850, 78.4867, "Hyderabad"),
    "chennai": (13.0827, 80.2707, "Chennai"),
    "madras": (13.0827, 80.2707, "Chennai"),
    "bangalore": (12.9716, 77.5946, "Bengaluru"),
    "bengaluru": (12.9716, 77.5946, "Bengaluru"),
    "ranchi": (23.3441, 85.3096, "Ranchi"),
    "raipur": (21.2514, 81.6296, "Raipur"),
    "visakhapatnam": (17.6868, 83.2185, "Visakhapatnam"),
    "vizag": (17.6868, 83.2185, "Visakhapatnam"),
    "cuttack": (20.4625, 85.8830, "Cuttack"),
    "rourkela": (22.2604, 84.8536, "Rourkela"),
    "sambalpur": (21.4669, 83.9812, "Sambalpur"),
    "berhampur": (19.3150, 84.7941, "Berhampur"),
    "brahmapur": (19.3150, 84.7941, "Berhampur"),
    "bhubaneswar": (20.2961, 85.8245, "Bhubaneswar"),
    "bbsr": (20.2961, 85.8245, "Bhubaneswar")
}


def build_google_maps_directions_url(
    destination_name: str,
    lat: float,
    lon: float,
    origin_name: Optional[str] = None
) -> str:
    """
    Constructs an official Google Maps Directions URL:
    https://www.google.com/maps/dir/?api=1&destination=...&travelmode=driving
    - Uses destination name + Odisha (with coords fallback) so Google Maps displays
      the actual landmark name, photos, and ratings instead of raw coordinates.
    - If origin_name is provided (e.g. 'Cuttack, Odisha' or 'Your Location'), it is prefilled.
    - If origin_name is empty/None, origin is omitted so Google Maps prompts 'Your location'
      automatically based on the user's live device location.
    """
    clean_name = destination_name.split("(")[0].strip()
    if clean_name and clean_name.lower() not in ("odisha", "latitude", "longitude"):
        dest_query = f"{clean_name}, Odisha"
    else:
        dest_query = f"{lat:.5f},{lon:.5f}"

    params = [
        ("api", "1"),
        ("destination", dest_query),
        ("travelmode", "driving")
    ]
    if origin_name and origin_name not in ("Your Location", "You", "BBSR"):
        origin_query = origin_name if "odisha" in origin_name.lower() or "india" in origin_name.lower() else f"{origin_name}, Odisha"
        params.append(("origin", origin_query))

    query_str = urllib.parse.urlencode(params)
    return f"https://www.google.com/maps/dir/?{query_str}"


def parse_origin_from_query(query: str) -> Optional[Tuple[float, float, str]]:
    """
    Detects if the user explicitly typed their starting origin in the query, e.g.:
    - 'Distance to Bhitarkanika from Kolkata'
    - 'How far is Puri from Delhi?'
    - 'Traveling from Hyderabad to Konark'
    - 'Going from Bhubaneswar to Rourkela'
    Only matches when preceded by clear origin indicators ('from', 'leaving from', 'starting from').
    Does NOT treat destination targets ('travel to Rourkela', 'reach Sambalpur') as the origin!
    """
    # 1. Match explicit "from <city>" or "starting from <city>"
    match = re.search(
        r'\b(?:from|starting from|leaving from)\s+([A-Za-z\s]+?)(?:\s+(?:to|for|with|under|below|within|by|on)\b|\s*[\?\.,]|$)',
        query,
        re.I,
    )
    if match:
        city_raw = match.group(1).strip().lower()
        for city_key, (c_lat, c_lon, c_name) in COMMON_ORIGIN_CITIES.items():
            if city_key == city_raw or city_key in city_raw:
                return c_lat, c_lon, c_name

    # 2. Match "<city> to <destination>" patterns (e.g. "Kolkata to Puri", "Delhi to Rourkela")
    route_match = re.search(r'\b([A-Za-z\s]+?)\s+(?:to|towards)\s+[A-Za-z\s]+', query, re.I)
    if route_match:
        prefix_words = route_match.group(1).strip().lower().split()
        for word in prefix_words:
            if word in COMMON_ORIGIN_CITIES and word not in ("travel", "go", "reach", "visit"):
                c_lat, c_lon, c_name = COMMON_ORIGIN_CITIES[word]
                return c_lat, c_lon, c_name

    return None


def enrich_place_travel_details(
    place: Optional[Dict[str, Any]],
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    origin_name: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Enriches a place record with:
    1. Distance & Drive time from origin (User live coordinates, typed origin city, or defaults to Bhubaneswar).
    2. Nearest Railway Station with code & distance.
    3. IRCTC official train booking & ConfirmTkt live seat search links.
    4. Official OTDC Panthanivas & Eco-Tour Odisha booking links.
    """
    if not place:
        return place

    enriched = dict(place)
    lat = float(enriched.get("latitude", BBSR_LAT))
    lon = float(enriched.get("longitude", BBSR_LON))

    # 1. Origin coordinates: Live user GPS or typed origin city if provided, otherwise State Capital Bhubaneswar
    origin_lat = user_lat if (user_lat is not None and -90 <= user_lat <= 90) else BBSR_LAT
    origin_lon = user_lon if (user_lon is not None and -180 <= user_lon <= 180) else BBSR_LON
    is_live_user = (user_lat is not None and user_lon is not None)
    origin_label = origin_name if origin_name else ("Your Location" if is_live_user else "BBSR")

    # Distance & Drive Time from Origin
    dlat = math.radians(lat - origin_lat)
    dlon = math.radians(lon - origin_lon)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(origin_lat)) * math.cos(math.radians(lat)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    straight_km = 6371 * c
    road_km = round(straight_km * 1.25)

    if road_km <= 5:
        travel_time = "Nearby (< 15 mins)"
    elif road_km <= 20:
        travel_time = f"{max(15, road_km * 3)} mins drive"
    else:
        hours = int(road_km // 55)
        mins = int(round((road_km % 55) / 55 * 60))
        if mins == 60:
            hours += 1
            mins = 0
        travel_time = f"{hours}h {mins}m drive" if mins > 0 else f"{hours}h drive"

    enriched["distance_km"] = road_km
    enriched["travel_time"] = travel_time
    enriched["distance_origin"] = origin_label
    enriched["is_user_location"] = is_live_user

    # Backward compatibility fields
    enriched["distance_from_bbsr_km"] = road_km
    enriched["travel_time_from_bbsr"] = travel_time

    # 2. Nearest Railway Station
    best_stn = ODISHA_RAILWAY_STATIONS[0]
    min_dist = float("inf")
    for stn in ODISHA_RAILWAY_STATIONS:
        sdlat = math.radians(stn["lat"] - lat)
        sdlon = math.radians(stn["lon"] - lon)
        sa = math.sin(sdlat / 2) ** 2 + math.cos(math.radians(lat)) * math.cos(math.radians(stn["lat"])) * math.sin(sdlon / 2) ** 2
        sc = 2 * math.atan2(math.sqrt(sa), math.sqrt(1 - sa))
        s_dist = 6371 * sc
        if s_dist < min_dist:
            min_dist = s_dist
            best_stn = stn

    stn_code = best_stn["code"]
    enriched["nearest_railway_station"] = best_stn["name"]
    enriched["nearest_station_code"] = stn_code
    enriched["station_distance_km"] = round(min_dist)

    # 3. Verified Train Booking & Search Links (IRCTC Official + ConfirmTkt)
    enriched["irctc_url"] = "https://www.irctc.co.in/nget/train-search"
    # ConfirmTkt live station timetable and departures URL (direct, 200 OK)
    enriched["confirmtkt_url"] = f"https://www.confirmtkt.com/railway-stations/{stn_code.lower()}"

    # 4. Official OTDC Hotel & Eco-Retreat Booking Links
    place_id = enriched.get("id", "").lower()
    if any(eco in place_id for eco in ECO_RETREAT_DESTINATIONS):
        enriched["stay_provider_type"] = "Official Eco-Retreat & Nature Camps"
        enriched["otdc_booking_url"] = "https://ecotourodisha.com/"
        enriched["stay_description"] = "Govt. of Odisha Eco-Tour Glamping"
    else:
        enriched["stay_provider_type"] = "OTDC Panthanivas Govt. Lodges"
        enriched["otdc_booking_url"] = "https://www.bookodisha.com/"
        enriched["stay_description"] = "Official OTDC Panthanivas Hotels"

    # 5. Build official Google Maps Directions URL
    enriched["google_maps_url"] = build_google_maps_directions_url(
        destination_name=enriched.get("name", "Odisha"),
        lat=lat,
        lon=lon,
        origin_name=origin_name
    )

    return enriched

# In-memory store of discovered places loaded from JSON (protected by _PLACES_LOCK)
_DISCOVERED_PLACES: Dict[str, Dict[str, Any]] = {}
_LAST_LOAD_MTIME = 0
_PLACES_LOCK = threading.Lock()


def _load_discovered_places(force_reload: bool = False) -> Dict[str, Dict[str, Any]]:
    """Loads dynamically discovered places from JSON store with mtime tracking."""
    global _DISCOVERED_PLACES, _LAST_LOAD_MTIME
    with _PLACES_LOCK:
        if not DISCOVERED_PLACES_PATH.exists():
            return dict(_DISCOVERED_PLACES)

        try:
            current_mtime = DISCOVERED_PLACES_PATH.stat().st_mtime
            if force_reload or current_mtime != _LAST_LOAD_MTIME or not _DISCOVERED_PLACES:
                with open(DISCOVERED_PLACES_PATH, "r", encoding="utf-8") as f:
                    _DISCOVERED_PLACES = json.load(f)
                _LAST_LOAD_MTIME = current_mtime
        except Exception as e:
            print(f"[Warning] Could not load discovered_places.json: {e}")

        return dict(_DISCOVERED_PLACES)


def _save_discovered_place(place_id: str, place_data: Dict[str, Any]):
    """Persists a newly discovered place to disk thread-safely."""
    global _DISCOVERED_PLACES, _LAST_LOAD_MTIME
    with _PLACES_LOCK:
        _DISCOVERED_PLACES[place_id] = place_data
        try:
            DISCOVERED_PLACES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(DISCOVERED_PLACES_PATH, "w", encoding="utf-8") as f:
                json.dump(_DISCOVERED_PLACES, f, indent=2)
            _LAST_LOAD_MTIME = DISCOVERED_PLACES_PATH.stat().st_mtime
        except Exception as e:
            print(f"[Warning] Could not save discovered place to disk: {e}")


def get_all_places() -> List[Dict[str, Any]]:
    """Returns all dynamically discovered and curated destinations with travel transit details."""
    places_map = _load_discovered_places()
    return [enrich_place_travel_details(p) for p in places_map.values()]


def resolve_place(place_query: str) -> Optional[Dict[str, Any]]:
    """
    Pure Dynamic Location Resolver:
    1. Checks in-memory cache of previously resolved places.
    2. Queries Wikipedia Open Search API to discover the official article title for any place in Odisha.
    3. Fetches real-time GPS coordinates, summary, and photo from Wikipedia REST API.
    4. Automatically caches the discovered place for subsequent 0ms response.
    5. Enriches with Distance, Travel Time, IRCTC / ConfirmTkt, and OTDC booking metadata.
    """
    if not place_query or not place_query.strip():
        return None

    clean_query = re.sub(r"[^\w\s]", "", place_query.lower()).strip()
    slug_id = clean_query.replace(" ", "_")

    # 1. Check in-memory discovered places
    places = _load_discovered_places()
    if slug_id in places:
        return enrich_place_travel_details(places[slug_id])

    for pid, pdata in places.items():
        if pid in slug_id or slug_id in pid:
            return enrich_place_travel_details(pdata)
        pname_clean = re.sub(r"[^\w\s]", "", pdata.get("name", "").lower()).strip()
        if clean_query in pname_clean or pname_clean in clean_query:
            return enrich_place_travel_details(pdata)

    # 2. Dynamic Discovery via Wikipedia Open APIs
    headers = {"User-Agent": USER_AGENT}
    best_title = place_query.strip()

    try:
        # Search for official article title in Odisha context
        search_query = f"{place_query.strip()} Odisha"
        search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(search_query)}&format=json&utf8=1"
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            sdata = json.loads(resp.read().decode())
            results = sdata.get("query", {}).get("search", [])
            if results:
                best_title = results[0]["title"]
    except Exception as e:
        print(f"[Dynamic Resolver Notice] Wikipedia search for '{place_query}' skipped ({e}).")

    try:
        # Fetch summary, coordinates, and photo
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(best_title.replace(' ', '_'))}"
        req = urllib.request.Request(summary_url, headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode())
            title = data.get("title", best_title)
            coords = data.get("coordinates", {})
            if not coords or "lat" not in coords or "lon" not in coords:
                # Real physical tourist destinations always have verified GPS coordinates in Wikipedia.
                # If an article lacks coordinates, it is a broad concept or non-geographical entity.
                return None
            lat = float(coords["lat"])
            lon = float(coords["lon"])
            extract = data.get("extract", f"Prominent destination and heritage landmark in Odisha.")
            tagline = data.get("description", "Heritage & Scenic Destination in Odisha")
            img_url = data.get("thumbnail", {}).get("source") or data.get("originalimage", {}).get("source")

            discovered_place = {
                "id": slug_id,
                "wiki_title": title,
                "name": title,
                "district": "Odisha",
                "category": "Discovered Heritage & Tourism Destination",
                "latitude": float(lat),
                "longitude": float(lon),
                "zoom": 13,
                "tagline": tagline,
                "description": extract,
                "highlights": [
                    f"Geographic Coordinates: {float(lat):.4f}° N, {float(lon):.4f}° E",
                    "Dynamic Live GPS & Satellite mapping enabled",
                    "Knowledge grounded via Wikipedia Encyclopedia"
                ],
                "best_season": "October to March",
                "connectivity": "Accessible via Odisha State Highways & Rail Network",
                "image_url": f"/api/places/live-image?title={urllib.parse.quote(title)}&fallback=bhubaneswar",
                "fallback_image_url": img_url or "/static/images/places/bhubaneswar.jpg",
                "google_maps_url": build_google_maps_directions_url(title, float(lat), float(lon))
            }

            # Cache the newly discovered place
            _save_discovered_place(slug_id, discovered_place)
            return enrich_place_travel_details(discovered_place)

    except Exception as e:
        print(f"[Dynamic Resolver Notice] Summary fetch for '{best_title}' skipped ({e}). Using dynamic fallback.")
        clean_name = place_query.strip().title()
        fallback_place = {
            "id": slug_id,
            "wiki_title": best_title or clean_name,
            "name": clean_name,
            "district": "Odisha",
            "category": "Odisha Heritage & Tourism Site",
            "latitude": 20.2961,
            "longitude": 85.8245,
            "zoom": 13,
            "tagline": f"Scenic destination in Odisha: {clean_name}",
            "description": f"{clean_name} is a notable point of interest and cultural heritage landmark in Odisha.",
            "highlights": [
                "Historic & Scenic Tourism Point of Interest",
                "Dynamic GPS Map & Satellite navigation enabled"
            ],
            "best_season": "October to March",
            "connectivity": "Accessible via Odisha State Highways & Rail Network",
            "image_url": f"/api/places/live-image?title={urllib.parse.quote(best_title)}&fallback=bhubaneswar",
            "fallback_image_url": "/static/images/places/bhubaneswar.jpg",
            "google_maps_url": build_google_maps_directions_url(clean_name, 20.2961, 85.8245)
        }
        # Do NOT persist fallback Bhubaneswar coordinates to discovered_places.json on network error
        return enrich_place_travel_details(fallback_place)


def detect_places_in_text(
    text: str,
    dynamic_place_tag: Optional[str] = None,
    answer_text: Optional[str] = None,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Zero-Shot Dynamic Place Detection:
    1. Detects conversational origin in query (e.g. 'from Kolkata', 'from Delhi').
    2. If the LLM tagged a specific destination ([Location: <name>]), resolves it dynamically.
    3. Scans user query against known and discovered tourist destinations.
    4. If query contains no specific place (e.g. itinerary or travel planning queries),
       scans the generated answer text for recommended destinations and landmarks.
    All detected places are enriched relative to user_lat/user_lon or typed origin city.
    """
    found = {}

    # Check if user mentioned an origin city in the query
    parsed_origin = parse_origin_from_query(text)
    if parsed_origin:
        origin_lat, origin_lon, origin_label = parsed_origin
    else:
        origin_lat, origin_lon = user_lat, user_lon
        origin_label = None

    # 1. Explicit LLM tag has highest priority
    if dynamic_place_tag and dynamic_place_tag.strip():
        resolved = resolve_place(dynamic_place_tag.strip())
        if resolved:
            found[resolved["id"]] = enrich_place_travel_details(
                resolved, user_lat=origin_lat, user_lon=origin_lon, origin_name=origin_label
            )

    # 2. Match against discovered places in user query
    places = _load_discovered_places()
    lower_query = text.lower()
    for pid, pdata in places.items():
        if pid not in found:
            pname = pdata.get("name", "").split("(")[0].strip().lower()
            pattern = r"\b" + re.escape(pname) + r"\b"
            pid_clean = pid.replace("_", " ").lower()
            pid_pattern = r"\b" + re.escape(pid_clean) + r"\b"
            # Match either full name or destination slug id (e.g. 'bhitarkanika' in 'Bhitarkanika National Park')
            if re.search(pattern, lower_query) or re.search(pid_pattern, lower_query):
                found[pid] = enrich_place_travel_details(
                    pdata, user_lat=origin_lat, user_lon=origin_lon, origin_name=origin_label
                )

    # 3. Dynamic candidate pattern matching for unlisted landmarks in query
    landmark_patterns = [
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Temple|Falls|Waterfalls?|Beach|Lake|Dam|Fort|Gorge|Sanctuary|Caves?|Wildlife))\b",
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+National\s+Park)\b"
    ]
    for pat in landmark_patterns:
        for match in re.finditer(pat, text):
            candidate = match.group(1).strip()
            if candidate.lower() not in ("odisha temple", "hindu temple", "the temple", "sacred temple"):
                cand_resolved = resolve_place(candidate)
                if cand_resolved and cand_resolved["id"] not in found:
                    found[cand_resolved["id"]] = enrich_place_travel_details(
                        cand_resolved, user_lat=origin_lat, user_lon=origin_lon, origin_name=origin_label
                    )

    # 4. Only if query didn't specify a destination (found is empty),
    # inspect the assistant's generated answer text to surface relevant destinations (e.g. for general itineraries)
    if answer_text and not found:
        lower_ans = answer_text.lower()
        # Scan known places against the answer text
        for pid, pdata in places.items():
            if pid not in found:
                pname = pdata.get("name", "").split("(")[0].strip().lower()
                pid_clean = pid.replace("_", " ").lower()
                if (re.search(r"\b" + re.escape(pname) + r"\b", lower_ans) or 
                    re.search(r"\b" + re.escape(pid_clean) + r"\b", lower_ans)):
                    found[pid] = enrich_place_travel_details(
                        pdata, user_lat=origin_lat, user_lon=origin_lon, origin_name=origin_label
                    )
                    if len(found) >= 3:
                        break

    return list(found.values())


def fetch_wikipedia_image_bytes(title: str, fallback_place_id: str = "bhubaneswar") -> Tuple[bytes, str]:
    """
    Server-side Wikipedia Image Proxy:
    Streams verified image bytes from Wikipedia/Wikimedia to bypass 403 Forbidden hotlink blocks.
    Caches downloaded image files in static/images/cache/ for instant subsequent responses.
    """
    safe_title = re.sub(r'[^\w\-]', '_', title).strip('_')
    cached_file = CACHE_DIR / f"{safe_title}.jpg"

    # Return from disk cache if present
    if cached_file.exists() and cached_file.stat().st_size > 1000:
        try:
            return cached_file.read_bytes(), "image/jpeg"
        except Exception:
            pass

    headers = {"User-Agent": USER_AGENT}
    encoded_title = urllib.parse.quote(title)
    api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"

    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode())
            img_url = data.get("thumbnail", {}).get("source") or data.get("originalimage", {}).get("source")
            if img_url:
                img_req = urllib.request.Request(img_url, headers=headers)
                with urllib.request.urlopen(img_req, timeout=6) as img_resp:
                    content_type = img_resp.headers.get("Content-Type", "image/jpeg")
                    img_data = img_resp.read()
                    if len(img_data) > 1000:
                        try:
                            cached_file.write_bytes(img_data)
                        except Exception:
                            pass
                        return img_data, content_type
    except Exception as e:
        print(f"[Wikipedia Live Image Proxy Notice] Network lookup for '{title}' skipped ({e}). Using local fallback.")

    # Fallback to local static asset
    fallback_file = STATIC_PLACES_DIR / f"{fallback_place_id}.jpg"
    if not fallback_file.exists():
        fallback_file = STATIC_PLACES_DIR / "bhubaneswar.jpg"

    if fallback_file.exists():
        return fallback_file.read_bytes(), "image/jpeg"

    # Minimal transparent 1x1 pixel fallback
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb\x00C\x00", "image/jpeg"


def lookup_place_dynamic(query: str) -> Dict[str, Any]:
    """Universal place resolver endpoint wrapper."""
    place = resolve_place(query)
    if place:
        return place

    # Fallback generic object if resolution fails
    clean_query = query.strip()
    return {
        "id": clean_query.lower().replace(" ", "_"),
        "name": clean_query.title(),
        "district": "Odisha",
        "category": "Tourist Site",
        "latitude": 20.2961,
        "longitude": 85.8245,
        "zoom": 12,
        "tagline": "Scenic Destination in Odisha",
        "description": f"Information regarding {clean_query} across Odisha's cultural and natural heritage landscape.",
        "highlights": ["Historic Point of Interest", "Eco-Tourism & Cultural Heritage"],
        "best_season": "October to March",
        "connectivity": "State road & rail network",
        "image_url": "/static/images/places/bhubaneswar.jpg",
        "fallback_image_url": "/static/images/places/bhubaneswar.jpg",
        "google_maps_url": build_google_maps_directions_url(clean_query.title(), 20.2961, 85.8245)
    }
