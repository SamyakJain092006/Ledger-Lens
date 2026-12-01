"""Static reference data: cities, currencies, merchant category codes (MCCs).

FX rates are illustrative static values, used only to give each currency
realistic magnitudes. No currency conversion happens anywhere downstream.
"""

from __future__ import annotations

import numpy as np

# (name, country, lat, lon, currency, relative weight)
CITIES: list[tuple[str, str, float, float, str, float]] = [
    ("Mumbai", "IN", 19.0760, 72.8777, "INR", 10),
    ("Delhi", "IN", 28.6139, 77.2090, "INR", 9),
    ("Bengaluru", "IN", 12.9716, 77.5946, "INR", 8),
    ("Hyderabad", "IN", 17.3850, 78.4867, "INR", 5),
    ("Chennai", "IN", 13.0827, 80.2707, "INR", 5),
    ("Kolkata", "IN", 22.5726, 88.3639, "INR", 5),
    ("Pune", "IN", 18.5204, 73.8567, "INR", 4),
    ("New York", "US", 40.7128, -74.0060, "USD", 6),
    ("San Francisco", "US", 37.7749, -122.4194, "USD", 4),
    ("Chicago", "US", 41.8781, -87.6298, "USD", 3),
    ("Toronto", "CA", 43.6532, -79.3832, "CAD", 2),
    ("London", "GB", 51.5074, -0.1278, "GBP", 5),
    ("Paris", "FR", 48.8566, 2.3522, "EUR", 3),
    ("Berlin", "DE", 52.5200, 13.4050, "EUR", 3),
    ("Dubai", "AE", 25.2048, 55.2708, "AED", 4),
    ("Singapore", "SG", 1.3521, 103.8198, "SGD", 4),
    ("Sydney", "AU", -33.8688, 151.2093, "AUD", 2),
]

# Units of local currency per 1 USD (illustrative).
FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 83.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "CAD": 1.36,
    "AED": 3.67,
    "SGD": 1.34,
    "AUD": 1.52,
}

# (mcc, description, median ticket in USD, lognormal sigma, legit weight, risky)
MCCS: list[tuple[int, str, float, float, float, bool]] = [
    (5411, "Grocery stores, supermarkets", 35, 0.6, 20, False),
    (5812, "Restaurants", 25, 0.6, 15, False),
    (5814, "Fast food", 9, 0.5, 12, False),
    (4121, "Taxis and rideshare", 14, 0.6, 9, False),
    (5541, "Fuel stations", 40, 0.4, 8, False),
    (5912, "Pharmacies", 18, 0.6, 6, False),
    (4111, "Commuter transport", 4, 0.5, 6, False),
    (5815, "Digital goods and media", 10, 0.8, 6, False),
    (5311, "Department stores", 60, 0.8, 5, False),
    (5651, "Clothing stores", 55, 0.7, 5, False),
    (5999, "Miscellaneous retail", 30, 0.8, 3, False),
    (5732, "Electronics stores", 150, 0.9, 3, False),
    (7011, "Hotels and lodging", 140, 0.6, 2, False),
    (4511, "Airlines", 300, 0.7, 1, False),
    # Risky categories: favoured by fraudsters, but legit cardholders use them too
    # (a non-zero weight here keeps "risky MCC" from being a perfect fraud label).
    (5944, "Jewelry stores", 400, 0.8, 0.4, True),
    (7995, "Gambling", 80, 0.9, 0.3, True),
    (4829, "Money transfer / wire", 200, 0.8, 0.3, True),
]

# Relative likelihood of a purchase in each hour of the day (0-23).
HOUR_WEIGHTS = [
    0.6, 0.3, 0.15, 0.1, 0.1, 0.2, 0.6, 1.5, 3, 4, 5, 6,
    7, 6.5, 6, 5.5, 6, 7, 8, 8, 7, 5, 3, 1.5,
]  # fmt: skip

# ---- Derived numpy arrays (index-aligned with the lists above) -----------

N_CITY = len(CITIES)
N_MCC = len(MCCS)

CITY_NAME = np.array([c[0] for c in CITIES])
CITY_LAT = np.array([c[2] for c in CITIES])
CITY_LON = np.array([c[3] for c in CITIES])
CITY_CCY = np.array([c[4] for c in CITIES])
CITY_FX = np.array([FX_PER_USD[c[4]] for c in CITIES])
CITY_P = np.array([c[5] for c in CITIES], dtype=float)
CITY_P /= CITY_P.sum()

MCC_CODE = np.array([m[0] for m in MCCS], dtype=np.int64)
MCC_MEDIAN_USD = np.array([m[2] for m in MCCS])
MCC_SIGMA = np.array([m[3] for m in MCCS])
MCC_RISKY = np.array([m[5] for m in MCCS])
LEGIT_MCC_P = np.array([m[4] for m in MCCS], dtype=float)
LEGIT_MCC_P /= LEGIT_MCC_P.sum()
RISKY_MCC_IDX = np.flatnonzero(MCC_RISKY)

HOUR_P = np.array(HOUR_WEIGHTS, dtype=float)
HOUR_P /= HOUR_P.sum()

EARTH_RADIUS_KM = 6371.0088


def mcc_index(code: int) -> int:
    return int(np.flatnonzero(code == MCC_CODE)[0])


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works element-wise on numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


CITY_DIST_KM = haversine_km(
    CITY_LAT[:, None], CITY_LON[:, None], CITY_LAT[None, :], CITY_LON[None, :]
)
