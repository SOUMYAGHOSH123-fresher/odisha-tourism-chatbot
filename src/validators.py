"""
Deterministic Python Validation Gates for Odisha Tourism Multi-Agent System.

Enforces non-LLM business rules before and after agent execution:
1. Odisha Geographic Scope Gate (destination must be in Odisha; origin can be anywhere).
2. Trip Input Gate (validates dates, traveler counts, and budget via TripPlanRequest).
3. Price / Currency / Budget Gate (normalizes to INR, rejects <= 0, enforces max_budget_inr).
4. URL Allowlist & Optional TTL-Cached Reachability Gate.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar
import re
import threading
import time
import urllib.parse
import urllib.request

from src.places import ECO_RETREAT_DESTINATIONS, ODISHA_RAILWAY_STATIONS, _load_discovered_places
from src.schemas import BudgetEvaluation, TripPlanRequest

T = TypeVar("T")

ALLOWED_BOOKING_DOMAINS = frozenset({
    "irctc.co.in",
    "confirmtkt.com",
    "ixigo.com",
    "bookodisha.com",
    "ecotourodisha.com",
    "odishatourism.gov.in",
    "google.com",
    "wikipedia.org",
    "makemytrip.com",
    "goibibo.com",
    "skyscanner.co.in",
    "airindia.com",
    "goindigo.in",
})

# All 30 Odisha districts + major tourist hubs/airports for deterministic scope checking
ODISHA_DISTRICTS_AND_HUBS = frozenset({
    "odisha", "orissa", "angul", "balangir", "bolangir", "balasore", "baleswar",
    "bargarh", "bhadrak", "boudh", "cuttack", "deogarh", "dhenkanal", "gajapati",
    "ganjam", "jagatsinghpur", "jajpur", "jharsuguda", "kalahandi", "kandhamal",
    "kendrapara", "kendujhar", "keonjhar", "khordha", "khurda", "koraput",
    "malkangiri", "mayurbhanj", "nabarangpur", "nayagarh", "nuapada", "puri",
    "rayagada", "sambalpur", "subarnapur", "sonepur", "sundargarh", "rourkela",
    "bhubaneswar", "bbsr", "bbs", "bbi", "konark", "chilika", "gopalpur",
    "baripada", "jeypore", "jpy", "jrg", "rrk", "berhampur", "brahmapur",
    "paradeep", "paradip", "similipal", "bhitarkanika", "satkosia", "daringbadi",
    "hirakud", "dhauli", "lingaraj", "jagannath", "raghurajpur", "taptapani",
    "chandipur", "talasari", "deomali", "gupteswar", "harishankar", "nrusinghanath",
    "kapilash", "barabati", "udayagiri", "khandagiri", "lalitgiri", "ratnagiri",
    "debrigarh", "khandadhar", "taratarini", "bhetnoi",
})

_URL_CACHE_LOCK = threading.Lock()
_URL_REACHABILITY_CACHE: Dict[str, Tuple[bool, float]] = {}
_URL_CACHE_TTL_SECONDS = 600.0


def is_odisha_destination(destination: str) -> bool:
    """
    Deterministically checks whether a destination string refers to a place in Odisha.
    Checks Odisha districts/hubs, railway station codes/names, eco-retreat sites,
    and cached discovered_places.json entries.
    """
    if not destination or not destination.strip():
        return False

    clean = re.sub(r"[^\w\s]", " ", destination.lower()).strip()
    tokens = set(clean.split())

    if tokens & ODISHA_DISTRICTS_AND_HUBS:
        return True

    for stn in ODISHA_RAILWAY_STATIONS:
        if stn["code"].lower() in tokens or stn["name"].split("(")[0].strip().lower() in clean:
            return True

    if any(eco in clean for eco in ECO_RETREAT_DESTINATIONS):
        return True

    discovered = _load_discovered_places()
    for pid, pdata in discovered.items():
        pname = pdata.get("name", "").split("(")[0].strip().lower()
        if pid.replace("_", " ") in clean or (pname and pname in clean):
            return True

    return False


def validate_trip_inputs(req: TripPlanRequest) -> TripPlanRequest:
    """
    Validates a TripPlanRequest against business & geographic rules:
    - Destination must be inside Odisha (origin may be anywhere).
    - Dates, traveler counts, and budget are already enforced by Pydantic.
    """
    if not is_odisha_destination(req.destination):
        raise ValueError(
            f"Destination '{req.destination}' is outside Odisha or unrecognized. "
            "This assistant only plans trips and bookings within Odisha."
        )
    return req


def validate_price_entry(price_numeric: int, currency: str = "INR") -> int:
    """Ensures price is strictly positive and currency is INR."""
    if (currency or "").upper().strip() != "INR":
        raise ValueError(f"Unsupported currency '{currency}'. Only INR is supported.")
    if price_numeric <= 0:
        raise ValueError(f"Price must be greater than 0 INR, got {price_numeric}.")
    return price_numeric


def filter_by_budget(
    items: Sequence[T],
    max_budget_inr: Optional[int],
    price_getter: Callable[[T], int],
    currency_getter: Optional[Callable[[T], str]] = None,
) -> List[T]:
    """
    Validates prices/currencies on all items and filters by max_budget_inr if provided.
    """
    validated: List[T] = []
    for item in items:
        price = price_getter(item)
        currency = currency_getter(item) if currency_getter else "INR"
        validate_price_entry(price, currency)
        if max_budget_inr is None or price <= max_budget_inr:
            validated.append(item)
    return validated


def evaluate_budget_breakdown(
    items: Sequence[T],
    max_budget_inr: Optional[int],
    price_getter: Callable[[T], int],
    is_estimated_getter: Callable[[T], bool],
    currency_getter: Optional[Callable[[T], str]] = None,
) -> BudgetEvaluation:
    """
    Separates live-verified vs. benchmark-estimated INR totals so the Output Gate
    never claims a budget is confirmed from rough estimates.
    """
    verified_total = 0
    estimated_total = 0

    for item in items:
        price = price_getter(item)
        currency = currency_getter(item) if currency_getter else "INR"
        validate_price_entry(price, currency)
        if is_estimated_getter(item):
            estimated_total += price
        else:
            verified_total += price

    combined = verified_total + estimated_total
    if max_budget_inr is None:
        status = "no_budget_cap"
    elif combined > max_budget_inr:
        status = "over_budget"
    elif estimated_total > 0:
        status = "within_budget_estimated"
    else:
        status = "within_budget_verified"

    return BudgetEvaluation(
        verified_total_inr=verified_total,
        estimated_total_inr=estimated_total,
        combined_total_inr=combined,
        max_budget_inr=max_budget_inr,
        currency="INR",
        budget_status=status,
    )


def is_url_allowed(url: str) -> bool:
    """
    Checks that a URL uses https:// and its hostname belongs to ALLOWED_BOOKING_DOMAINS
    (exact domain or subdomain match, preventing suffix spoofing like 'irctc.co.in.evil.com').
    """
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception:
        return False

    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False

    host = parsed.hostname.lower().rstrip(".")
    return any(host == domain or host.endswith(f".{domain}") for domain in ALLOWED_BOOKING_DOMAINS)


def check_url_reachable(url: str, timeout: float = 3.0) -> bool:
    """
    Checks if an allowlisted URL responds with 2xx/3xx, using a thread-safe TTL cache.
    """
    if not is_url_allowed(url):
        return False

    now = time.monotonic()
    with _URL_CACHE_LOCK:
        cached = _URL_REACHABILITY_CACHE.get(url)
        if cached is not None and (now - cached[1]) < _URL_CACHE_TTL_SECONDS:
            return cached[0]

    reachable = False
    headers = {"User-Agent": "OdishaTourismAI-LinkValidator/1.0"}
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    reachable = True
                    break
        except Exception:
            continue

    with _URL_CACHE_LOCK:
        _URL_REACHABILITY_CACHE[url] = (reachable, now)
    return reachable


def validate_and_filter_urls(urls: Sequence[str], verify_reachable: bool = False) -> List[str]:
    """Filters a sequence of URLs to only allowlisted (and optionally reachable) links."""
    result: List[str] = []
    for url in urls:
        if not is_url_allowed(url):
            continue
        if verify_reachable and not check_url_reachable(url):
            continue
        result.append(url)
    return result
