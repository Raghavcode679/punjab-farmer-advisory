"""
Punjab Market/Mandi Database
Real APMC mandis with distances from each district, MSP prices, and transport costs.
"""
import math
from typing import Dict, List

# ══════════════════════════════════════════════════════════════
# APMC MANDIS IN PUNJAB — real markets with coordinates
# ══════════════════════════════════════════════════════════════
MANDIS = [
    # Major mandis with lat, lon, district, crops traded
    {"name": "Ludhiana APMC", "lat": 30.9100, "lon": 75.8600, "district": "Ludhiana", "crops": ["Wheat", "Rice", "Maize", "Mustard", "Gram"], "capacity": "Large", "facilities": ["Cold Storage", "Weighbridge", "Online Trading"]},
    {"name": "Jalandhar APMC", "lat": 31.3200, "lon": 75.5800, "district": "Jalandhar", "crops": ["Wheat", "Rice", "Maize", "Sugarcane"], "capacity": "Large", "facilities": ["Cold Storage", "Weighbridge"]},
    {"name": "Amritsar APMC", "lat": 31.6300, "lon": 74.8700, "district": "Amritsar", "crops": ["Wheat", "Rice", "Maize", "Mustard"], "capacity": "Large", "facilities": ["Cold Storage", "Weighbridge", "Online Trading"]},
    {"name": "Patiala APMC", "lat": 30.3400, "lon": 76.3900, "district": "Patiala", "crops": ["Wheat", "Rice", "Mustard", "Gram"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Sangrur APMC", "lat": 30.2500, "lon": 75.8500, "district": "Sangrur", "crops": ["Wheat", "Rice", "Mustard", "Gram"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Bathinda APMC", "lat": 30.2100, "lon": 74.9500, "district": "Bathinda", "crops": ["Cotton", "Wheat", "Mustard", "Rice"], "capacity": "Large", "facilities": ["Cold Storage", "Weighbridge", "Cotton Processing"]},
    {"name": "Ferozepur APMC", "lat": 30.9200, "lon": 74.6200, "district": "Ferozepur", "crops": ["Cotton", "Wheat", "Rice", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Moga APMC", "lat": 30.8200, "lon": 75.1800, "district": "Moga", "crops": ["Cotton", "Wheat", "Rice", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Hoshiarpur APMC", "lat": 31.5100, "lon": 75.9100, "district": "Hoshiarpur", "crops": ["Rice", "Maize", "Wheat", "Litchi"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Gurdaspur APMC", "lat": 32.0400, "lon": 74.7500, "district": "Gurdaspur", "crops": ["Rice", "Wheat", "Maize", "Citrus"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Rupnagar APMC", "lat": 30.9700, "lon": 76.5300, "district": "Rupnagar", "crops": ["Rice", "Maize", "Wheat", "Mango"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Faridkot APMC", "lat": 30.6700, "lon": 74.7400, "district": "Faridkot", "crops": ["Cotton", "Wheat", "Mustard", "Rice"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Muktsar APMC", "lat": 30.4800, "lon": 74.5200, "district": "Muktsar", "crops": ["Cotton", "Wheat", "Guar", "Rice"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Kapurthala APMC", "lat": 31.3800, "lon": 75.4000, "district": "Kapurthala", "crops": ["Rice", "Wheat", "Sugarcane", "Maize"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Nawanshahr APMC", "lat": 31.1200, "lon": 75.9800, "district": "Nawanshahr", "crops": ["Rice", "Maize", "Wheat", "Litchi"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Tarn Taran APMC", "lat": 31.4500, "lon": 74.9300, "district": "Tarn Taran", "crops": ["Rice", "Wheat", "Cotton", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Barnala APMC", "lat": 30.3800, "lon": 75.5500, "district": "Barnala", "crops": ["Rice", "Wheat", "Cotton", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Pathankot APMC", "lat": 32.2600, "lon": 75.6500, "district": "Pathankot", "crops": ["Rice", "Maize", "Wheat", "Mango"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Fazilka APMC", "lat": 30.4000, "lon": 74.0300, "district": "Fazilka", "crops": ["Cotton", "Wheat", "Guar", "Rice"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Malerkotla APMC", "lat": 30.5300, "lon": 75.8800, "district": "Malerkotla", "crops": ["Rice", "Wheat", "Cotton", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    # Additional well-known mandis outside home district
    {"name": "Khanna APMC (Asia's Largest Grain Market)", "lat": 30.7000, "lon": 76.2100, "district": "Ludhiana", "crops": ["Wheat", "Rice", "Maize", "Mustard", "Gram", "Barley"], "capacity": "Very Large", "facilities": ["Cold Storage", "Weighbridge", "Online Trading", "Transport Hub"]},
    {"name": "Khanna APMC", "lat": 30.7000, "lon": 76.2100, "district": "Ludhiana", "crops": ["Wheat", "Rice"], "capacity": "Very Large", "facilities": ["All Facilities"]},
    {"name": "Pakhowal APMC", "lat": 30.8500, "lon": 75.7000, "district": "Ludhiana", "crops": ["Wheat", "Rice", "Maize"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Samrala APMC", "lat": 30.8400, "lon": 76.1900, "district": "Ludhiana", "crops": ["Wheat", "Rice", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Raikot APMC", "lat": 30.6500, "lon": 75.6000, "district": "Ludhiana", "crops": ["Wheat", "Cotton", "Rice"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Doraha APMC", "lat": 30.7700, "lon": 76.0200, "district": "Ludhiana", "crops": ["Wheat", "Rice", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Phillaur APMC", "lat": 31.0200, "lon": 75.7900, "district": "Jalandhar", "crops": ["Wheat", "Rice", "Maize"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Nakodar APMC", "lat": 31.1300, "lon": 75.4700, "district": "Jalandhar", "crops": ["Wheat", "Rice", "Sugarcane"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Mirthal APMC", "lat": 31.4500, "lon": 75.3800, "district": "Gurdaspur", "crops": ["Rice", "Wheat", "Maize"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Batala APMC", "lat": 31.8200, "lon": 75.2000, "district": "Gurdaspur", "crops": ["Rice", "Wheat", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Mukerian APMC", "lat": 31.6500, "lon": 75.5700, "district": "Hoshiarpur", "crops": ["Rice", "Wheat", "Maize"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Dasuya APMC", "lat": 31.8300, "lon": 75.6300, "district": "Hoshiarpur", "crops": ["Rice", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Anandpur Sahib APMC", "lat": 31.2300, "lon": 76.5000, "district": "Rupnagar", "crops": ["Rice", "Maize", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Morinda APMC", "lat": 30.7900, "lon": 76.5000, "district": "Rupnagar", "crops": ["Rice", "Wheat", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Sunam APMC", "lat": 30.1300, "lon": 75.8000, "district": "Sangrur", "crops": ["Wheat", "Rice", "Mustard", "Gram"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Lehra Gaga APMC", "lat": 30.1500, "lon": 75.6800, "district": "Sangrur", "crops": ["Wheat", "Rice", "Cotton"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Dhuri APMC", "lat": 30.3700, "lon": 75.8700, "district": "Sangrur", "crops": ["Wheat", "Rice", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Rampura Phul APMC", "lat": 30.2800, "lon": 75.2400, "district": "Bathinda", "crops": ["Cotton", "Wheat", "Mustard"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Talwandi Sabo APMC", "lat": 30.0500, "lon": 75.0800, "district": "Bathinda", "crops": ["Cotton", "Wheat", "Rice"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Bhagta Bhai Ka APMC", "lat": 30.4800, "lon": 75.1000, "district": "Bathinda", "crops": ["Cotton", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Zira APMC", "lat": 30.9700, "lon": 74.9800, "district": "Ferozepur", "crops": ["Cotton", "Wheat", "Rice"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Firozpur Cantt APMC", "lat": 30.9500, "lon": 74.6000, "district": "Ferozepur", "crops": ["Cotton", "Wheat"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Bagha Purana APMC", "lat": 30.6900, "lon": 74.7000, "district": "Moga", "crops": ["Cotton", "Wheat", "Rice"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Nihal Singh Wala APMC", "lat": 30.6800, "lon": 75.2500, "district": "Moga", "crops": ["Cotton", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Jaitu APMC", "lat": 30.5300, "lon": 74.8800, "district": "Faridkot", "crops": ["Cotton", "Wheat", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Gidderbaha APMC", "lat": 30.2000, "lon": 74.6700, "district": "Muktsar", "crops": ["Cotton", "Wheat", "Guar"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Malout APMC", "lat": 30.1900, "lon": 74.5000, "district": "Muktsar", "crops": ["Cotton", "Wheat", "Guar", "Rice"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Sultanpur Lodhi APMC", "lat": 31.2200, "lon": 75.1900, "district": "Kapurthala", "crops": ["Rice", "Wheat", "Sugarcane"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Phagwara APMC", "lat": 31.2200, "lon": 75.7700, "district": "Kapurthala", "crops": ["Wheat", "Rice", "Sugarcane"], "capacity": "Medium", "facilities": ["Weighbridge"]},
    {"name": "Balachaur APMC", "lat": 31.0700, "lon": 76.3000, "district": "Nawanshahr", "crops": ["Rice", "Maize", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Bhulath APMC", "lat": 31.5300, "lon": 75.1800, "district": "Tarn Taran", "crops": ["Rice", "Wheat", "Mustard"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Patti APMC", "lat": 31.2800, "lon": 74.8600, "district": "Tarn Taran", "crops": ["Rice", "Wheat", "Cotton"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Goniana APMC", "lat": 30.3200, "lon": 74.9500, "district": "Bathinda", "crops": ["Cotton", "Wheat"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Khuian Sarwar APMC", "lat": 30.5000, "lon": 74.2800, "district": "Fazilka", "crops": ["Cotton", "Wheat", "Guar"], "capacity": "Small", "facilities": ["Weighbridge"]},
    {"name": "Abohar APMC", "lat": 30.1400, "lon": 74.2000, "district": "Fazilka", "crops": ["Cotton", "Wheat", "Guar", "Citrus"], "capacity": "Medium", "facilities": ["Weighbridge", "Cold Storage"]},
]

# ══════════════════════════════════════════════════════════════
# CURRENT MSP PRICES (Government of India 2024-25)
# ══════════════════════════════════════════════════════════════
MSP_PRICES = {
    "Wheat":    {"msp": 2275, "unit": "quintal", "season": "Rabi", "mandi_premium": 50},
    "Rice":     {"msp": 2183, "unit": "quintal", "season": "Kharif", "mandi_premium": 30},
    "Cotton":   {"msp": 7020, "unit": "quintal", "season": "Kharif", "mandi_premium": 200, "note": "Long staple"},
    "Maize":    {"msp": 2090, "unit": "quintal", "season": "Kharif", "mandi_premium": 40},
    "Mustard":  {"msp": 5050, "unit": "quintal", "season": "Rabi", "mandi_premium": 80},
    "Gram":     {"msp": 5230, "unit": "quintal", "season": "Rabi", "mandi_premium": 100},
    "Moong":    {"msp": 8558, "unit": "quintal", "season": "Kharif", "mandi_premium": 150},
    "Urad":     {"msp": 7400, "unit": "quintal", "season": "Kharif", "mandi_premium": 120},
    "Barley":   {"msp": 1840, "unit": "quintal", "season": "Rabi", "mandi_premium": 30},
    "Soybean":  {"msp": 4600, "unit": "quintal", "season": "Kharif", "mandi_premium": 60},
    "Sugarcane":{"msp": 315,  "unit": "quintal", "season": "Annual", "mandi_premium": 10, "note": "FRP"},
    "Groundnut":{"msp": 5550, "unit": "quintal", "season": "Kharif", "mandi_premium": 80},
    "Guar":     {"msp": 4500, "unit": "quintal", "season": "Kharif", "mandi_premium": 200, "note": "Industrial demand"},
    "Onion":    {"msp": None, "unit": "quintal", "season": "Rabi", "mandi_premium": 0, "note": "No MSP - market price varies"},
    "Cumin":    {"msp": None, "unit": "quintal", "season": "Rabi", "mandi_premium": 0, "note": "Export market price"},
}

# Estimated market prices (MSP + mandi premium + demand factor)
MARKET_PRICES = {
    "Wheat": 2325, "Rice": 2213, "Cotton": 7220, "Maize": 2130,
    "Mustard": 5130, "Gram": 5330, "Moong": 8708, "Urad": 7520,
    "Barley": 1870, "Soybean": 4660, "Sugarcane": 325, "Groundnut": 5630,
    "Guar": 4700, "Onion": 1800, "Cumin": 14000,
}


def _haversine(lat1, lon1, lat2, lon2):
    """Calculate distance in km between two points."""
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def get_nearby_markets(district: str, crop: str = None, limit: int = 8) -> List[Dict]:
    """
    Find nearby markets for a district, sorted by distance.
    If crop is specified, prioritize markets that trade that crop.
    """
    from src.remote_sensing.data_fetcher import DISTRICT_DATA
    dd = DISTRICT_DATA.get(district)
    if not dd:
        return []

    farmer_lat, farmer_lon = dd["lat"], dd["lon"]
    results = []

    for mandi in MANDIS:
        dist_km = _haversine(farmer_lat, farmer_lon, mandi["lat"], mandi["lon"])
        # Transport cost: ~₹5-10 per km per quintal
        transport_cost_per_qtl = round(dist_km * 7)  # ₹7/km/quintal average

        # Calculate net price at this mandi
        crops_at_mandi = mandi["crops"]
        relevant_prices = {}
        for c in crops_at_mandi:
            msp = MSP_PRICES.get(c, {}).get("msp")
            market = MARKET_PRICES.get(c, 0)
            if msp:
                relevant_prices[c] = {"msp": msp, "market_price": market, "net_price": market - transport_cost_per_qtl}

        # Is this mandi good for the requested crop?
        crop_match = crop is None or crop in crops_at_mandi

        results.append({
            "name": mandi["name"],
            "distance_km": round(dist_km, 1),
            "travel_time_min": round(dist_km * 2),  # ~30 km/hr average
            "transport_cost_per_qtl": transport_cost_per_qtl,
            "district": mandi["district"],
            "capacity": mandi["capacity"],
            "facilities": mandi["facilities"],
            "crops_traded": crops_at_mandi,
            "prices": relevant_prices,
            "crop_match": crop_match,
            "rating": _mandi_rating(mandi, dist_km),
        })

    # Sort: crop-matching mandis first, then by distance
    results.sort(key=lambda x: (not x["crop_match"], x["distance_km"]))

    return results[:limit]


def _mandi_rating(mandi, dist_km):
    """Rate a mandi based on distance and facilities."""
    score = 100
    if dist_km > 50: score -= 30
    elif dist_km > 30: score -= 15
    elif dist_km > 15: score -= 5

    if mandi["capacity"] == "Very Large": score += 15
    elif mandi["capacity"] == "Large": score += 10
    elif mandi["capacity"] == "Medium": score += 5

    if "Online Trading" in mandi["facilities"]: score += 10
    if "Cold Storage" in mandi["facilities"]: score += 5

    return min(score, 100)


def get_market_summary(district: str, crops: List[str] = None) -> Dict:
    """Get a full market summary for a district."""
    if not crops:
        from src.remote_sensing.data_fetcher import DISTRICT_DATA
        dd = DISTRICT_DATA.get(district, {})
        crops = dd.get("major_crops", ["Wheat", "Rice"])

    nearby = get_nearby_markets(district, limit=10)
    best_mandi = nearby[0] if nearby else None

    crop_analysis = []
    for crop in crops:
        msp = MSP_PRICES.get(crop, {}).get("msp", 0)
        market = MARKET_PRICES.get(crop, 0)
        if msp:
            crop_analysis.append({
                "crop": crop,
                "msp_rs_qtl": msp,
                "market_price_rs_qtl": market,
                "premium_over_msp": market - msp,
                "transport_cost": best_mandi["transport_cost_per_qtl"] if best_mandi else 0,
                "net_price": market - (best_mandi["transport_cost_per_qtl"] if best_mandi else 0),
                "season": MSP_PRICES[crop].get("season", ""),
                "note": MSP_PRICES[crop].get("note", ""),
            })

    return {
        "district": district,
        "nearby_markets": nearby[:5],
        "crop_prices": crop_analysis,
        "nearest_mandi": best_mandi["name"] if best_mandi else "N/A",
        "nearest_distance_km": best_mandi["distance_km"] if best_mandi else 0,
        "tip": _get_selling_tip(district),
    }


def _get_selling_tip(district):
    """District-specific selling tips."""
    from src.remote_sensing.data_fetcher import DISTRICT_DATA
    dd = DISTRICT_DATA.get(district, {})
    zone = dd.get("zone", "")

    if "Western" in zone:
        return "Western Punjab has fewer mandis. Consider Khanna APMC (Asia's largest grain market) for better prices. Cotton sellers: Bathinda APMC has cotton processing units."
    if "Sub-Mountain" in zone:
        return "Sub-Mountain areas have smaller mandis. For fruits (mango, litchi), sell directly to commission agents for 10-15% better rates. Hoshiarpur APMC handles fresh produce."
    if "Trans-Ganga" in zone:
        return "Amritsar APMC offers online trading. For wheat/rice, compare prices at Amritsar and Gurdaspur mandis before selling."
    return "For best prices, sell during peak mandi hours (8-11 AM). Use e-NAM portal for online price comparison. Khanna APMC (30 km from Ludhiana) offers the best rates for grains."
