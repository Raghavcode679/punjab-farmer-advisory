"""
Crop Recommendation Engine v2
AI/ML-based crop diversification with PROFIT ANALYSIS and GROUNDWATER IMPACT scoring.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class CropRecommendation:
    """A single crop recommendation with full analysis."""
    crop_name: str
    crop_name_local: str
    confidence: float
    reason: str
    water_requirement_mm: float
    expected_yield: str
    expected_income_rs: int
    income_range_rs: str
    sowing_period: str
    harvesting_period: str
    zone_suitability: str
    irrigation_needed: bool
    input_cost_rs: int
    input_cost_range: str
    # New fields
    profit_per_hectare_rs: int
    profit_margin_pct: float
    groundwater_impact: str        # "very_low", "low", "moderate", "high", "very_high"
    groundwater_depletion_mm: float  # estimated mm of groundwater used
    water_productivity: float      # Rs income per mm water used
    sustainability_score: float    # 0-100 composite
    carbon_footprint: str
    soil_benefit: str              # "improves", "neutral", "depletes"
    labor_hours_per_ha: float
    market_demand: str             # "high", "moderate", "low"
    storage_required: bool
    insurance_available: bool
    government_support: str


PUNJAB_CROP_DB = {
    "rice": {
        "en": "Rice (Paddy)", "hi": "Dhaan", "pa": "Jhona",
        "water_mm": 1500, "temp_min": 20, "temp_max": 35,
        "ph_min": 5.5, "ph_max": 7.0, "rainfall_min": 800,
        "ndvi_min": 0.5, "ndvi_max": 0.9, "rainfall_ideal": 1200,
        "season": "kharif", "duration_days": 135,
        "yield_qha": "55-70", "income_rs": 52000, "income_range": "45,000-60,000",
        "cost_rs": 42000, "cost_range": "38,000-48,000",
        "zones": ["Central Plains", "Trans-Ganga Plains", "Sub-Mountain Tract"],
        "water_stress": "very_high", "carbon_footprint": "high",
        "predecessor": ["wheat", "mustard", "gram"],
        "soil_types": ["clay", "clay_loam", "loam"],
        "groundwater_depletion_mm": 900,
        "labor_hours": 220, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹2,183/quintal + PM-KISAN",
        "soil_benefit": "depletes",
    },
    "wheat": {
        "en": "Wheat", "hi": "Gehun", "pa": "Kanak",
        "water_mm": 550, "temp_min": 10, "temp_max": 25,
        "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 300,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 500,
        "season": "rabi", "duration_days": 135,
        "yield_qha": "48-55", "income_rs": 82000, "income_range": "70,000-95,000",
        "cost_rs": 32000, "cost_range": "28,000-36,000",
        "zones": ["Central Plains", "Trans-Ganga Plains", "Sub-Mountain Tract", "Western Plains"],
        "water_stress": "moderate", "carbon_footprint": "medium",
        "predecessor": ["rice", "cotton", "soybean", "moong"],
        "soil_types": ["loam", "clay_loam", "sandy_loam"],
        "groundwater_depletion_mm": 350,
        "labor_hours": 80, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹2,275/quintal + PM-KISAN",
        "soil_benefit": "neutral",
    },
    "maize": {
        "en": "Maize", "hi": "Makka", "pa": "Makki",
        "water_mm": 650, "temp_min": 18, "temp_max": 35,
        "ph_min": 5.5, "ph_max": 7.5, "rainfall_min": 400,
        "ndvi_min": 0.4, "ndvi_max": 0.8, "rainfall_ideal": 600,
        "season": "kharif", "duration_days": 110,
        "yield_qha": "60-80", "income_rs": 85000, "income_range": "70,000-1,00,000",
        "cost_rs": 27000, "cost_range": "24,000-30,000",
        "zones": ["Central Plains", "Sub-Mountain Tract", "Kandi", "Trans-Ganga Plains"],
        "water_stress": "medium", "carbon_footprint": "low",
        "predecessor": ["wheat", "mustard", "gram"],
        "soil_types": ["loam", "sandy_loam", "alluvial"],
        "groundwater_depletion_mm": 400,
        "labor_hours": 65, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹2,090/quintal + PM-KISAN",
        "soil_benefit": "neutral",
    },
    "cotton": {
        "en": "Cotton", "hi": "Kapaas", "pa": "Kapah",
        "water_mm": 800, "temp_min": 25, "temp_max": 40,
        "ph_min": 6.5, "ph_max": 8.0, "rainfall_min": 400,
        "ndvi_min": 0.4, "ndvi_max": 0.8, "rainfall_ideal": 600,
        "season": "kharif", "duration_days": 165,
        "yield_qha": "8-12", "income_rs": 90000, "income_range": "65,000-1,20,000",
        "cost_rs": 42000, "cost_range": "35,000-50,000",
        "zones": ["Western Plains", "Trans-Ganga Plains"],
        "water_stress": "high", "carbon_footprint": "medium",
        "predecessor": ["wheat", "mustard", "gram"],
        "soil_types": ["sandy_loam", "loam", "alluvial"],
        "groundwater_depletion_mm": 550,
        "labor_hours": 180, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP + CCI procurement",
        "soil_benefit": "neutral",
    },
    "mustard": {
        "en": "Mustard", "hi": "Sarson", "pa": "Sarson",
        "water_mm": 400, "temp_min": 10, "temp_max": 25,
        "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 250,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 400,
        "season": "rabi", "duration_days": 130,
        "yield_qha": "18-24", "income_rs": 72000, "income_range": "60,000-85,000",
        "cost_rs": 19000, "cost_range": "16,000-22,000",
        "zones": ["Central Plains", "Trans-Ganga Plains", "Western Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["rice", "cotton", "soybean"],
        "soil_types": ["loam", "sandy_loam", "alluvial"],
        "groundwater_depletion_mm": 200,
        "labor_hours": 45, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹5,050/quintal",
        "soil_benefit": "neutral",
    },
    "chickpea": {
        "en": "Chickpea (Gram)", "hi": "Chana", "pa": "Chole",
        "water_mm": 350, "temp_min": 15, "temp_max": 30,
        "ph_min": 6.0, "ph_max": 8.0, "rainfall_min": 200,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 350,
        "season": "rabi", "duration_days": 115,
        "yield_qha": "18-24", "income_rs": 75000, "income_range": "55,000-90,000",
        "cost_rs": 13000, "cost_range": "11,000-16,000",
        "zones": ["Central Plains", "Western Plains", "Trans-Ganga Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["rice", "cotton", "maize"],
        "soil_types": ["loam", "sandy_loam"],
        "groundwater_depletion_mm": 150,
        "labor_hours": 35, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹5,230/quintal + PMFBY",
        "soil_benefit": "improves",
    },
    "moong": {
        "en": "Green Gram (Moong)", "hi": "Moong", "pa": "Moong",
        "water_mm": 400, "temp_min": 25, "temp_max": 35,
        "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 300,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 450,
        "season": "kharif", "duration_days": 65,
        "yield_qha": "10-14", "income_rs": 58000, "income_range": "45,000-72,000",
        "cost_rs": 11000, "cost_range": "9,000-14,000",
        "zones": ["Central Plains", "Sub-Mountain Tract", "Kandi", "Western Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["wheat"],
        "soil_types": ["loam", "sandy_loam", "alluvial"],
        "groundwater_depletion_mm": 200,
        "labor_hours": 30, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹8,558/quintal + PMFBY",
        "soil_benefit": "improves",
    },
    "urad": {
        "en": "Black Gram (Urad)", "hi": "Urad", "pa": "Urad",
        "water_mm": 450, "temp_min": 25, "temp_max": 38,
        "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 350,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 500,
        "season": "kharif", "duration_days": 80,
        "yield_qha": "8-12", "income_rs": 55000, "income_range": "42,000-68,000",
        "cost_rs": 11000, "cost_range": "9,000-14,000",
        "zones": ["Central Plains", "Sub-Mountain Tract", "Kandi"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["wheat"],
        "soil_types": ["loam", "sandy_loam"],
        "groundwater_depletion_mm": 220,
        "labor_hours": 32, "market_demand": "moderate",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹7,400/quintal + PMFBY",
        "soil_benefit": "improves",
    },
    "barley": {
        "en": "Barley", "hi": "Jau", "pa": "Jawn",
        "water_mm": 400, "temp_min": 8, "temp_max": 22,
        "ph_min": 6.0, "ph_max": 8.5, "rainfall_min": 250,
        "ndvi_min": 0.2, "ndvi_max": 0.6, "rainfall_ideal": 350,
        "season": "rabi", "duration_days": 120,
        "yield_qha": "32-42", "income_rs": 62000, "income_range": "50,000-75,000",
        "cost_rs": 18000, "cost_range": "15,000-22,000",
        "zones": ["Western Plains", "Central Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["rice", "cotton", "moong"],
        "soil_types": ["sandy_loam", "loam"],
        "groundwater_depletion_mm": 200,
        "labor_hours": 40, "market_demand": "moderate",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹1,840/quintal",
        "soil_benefit": "neutral",
    },
    "soybean": {
        "en": "Soybean", "hi": "Soybean", "pa": "Soybean",
        "water_mm": 600, "temp_min": 22, "temp_max": 30,
        "ph_min": 6.0, "ph_max": 7.0, "rainfall_min": 400,
        "ndvi_min": 0.4, "ndvi_max": 0.8, "rainfall_ideal": 550,
        "season": "kharif", "duration_days": 100,
        "yield_qha": "14-20", "income_rs": 72000, "income_range": "58,000-88,000",
        "cost_rs": 18000, "cost_range": "15,000-22,000",
        "zones": ["Central Plains", "Trans-Ganga Plains"],
        "water_stress": "medium", "carbon_footprint": "low",
        "predecessor": ["wheat", "mustard"],
        "soil_types": ["loam", "clay_loam"],
        "groundwater_depletion_mm": 350,
        "labor_hours": 50, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹4,600/quintal",
        "soil_benefit": "improves",
    },
    "guar": {
        "en": "Cluster Bean (Guar)", "hi": "Guar", "pa": "Gwar",
        "water_mm": 350, "temp_min": 25, "temp_max": 40,
        "ph_min": 6.5, "ph_max": 8.5, "rainfall_min": 200,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 300,
        "season": "kharif", "duration_days": 90,
        "yield_qha": "10-14", "income_rs": 70000, "income_range": "50,000-95,000",
        "cost_rs": 11000, "cost_range": "9,000-14,000",
        "zones": ["Western Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["wheat", "mustard"],
        "soil_types": ["sandy", "sandy_loam"],
        "groundwater_depletion_mm": 150,
        "labor_hours": 35, "market_demand": "high",
        "storage": True, "insurance": False,
        "govt_support": "Industrial crop - gum industry demand",
        "soil_benefit": "improves",
    },
    "cumin": {
        "en": "Cumin (Jeera)", "hi": "Jeera", "pa": "Jeera",
        "water_mm": 300, "temp_min": 15, "temp_max": 30,
        "ph_min": 6.5, "ph_max": 8.0, "rainfall_min": 200,
        "ndvi_min": 0.2, "ndvi_max": 0.6, "rainfall_ideal": 300,
        "season": "rabi", "duration_days": 110,
        "yield_qha": "1.8-2.8", "income_rs": 120000, "income_range": "80,000-1,60,000",
        "cost_rs": 18000, "cost_range": "15,000-22,000",
        "zones": ["Western Plains"],
        "water_stress": "low", "carbon_footprint": "low",
        "predecessor": ["cotton", "maize", "moong"],
        "soil_types": ["sandy_loam", "loam"],
        "groundwater_depletion_mm": 120,
        "labor_hours": 60, "market_demand": "high",
        "storage": True, "insurance": False,
        "govt_support": "Export demand - high value spice",
        "soil_benefit": "neutral",
    },
    "onion": {
        "en": "Onion", "hi": "Pyaaz", "pa": "Pyaaz",
        "water_mm": 550, "temp_min": 15, "temp_max": 30,
        "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 300,
        "ndvi_min": 0.3, "ndvi_max": 0.7, "rainfall_ideal": 450,
        "season": "rabi", "duration_days": 120,
        "yield_qha": "200-300", "income_rs": 150000, "income_range": "1,00,000-2,00,000",
        "cost_rs": 45000, "cost_range": "38,000-55,000",
        "zones": ["Central Plains", "Trans-Ganga Plains"],
        "water_stress": "moderate", "carbon_footprint": "low",
        "predecessor": ["rice", "cotton"],
        "soil_types": ["loam", "sandy_loam"],
        "groundwater_depletion_mm": 300,
        "labor_hours": 150, "market_demand": "high",
        "storage": True, "insurance": False,
        "govt_support": "Price volatile - MSP not available",
        "soil_benefit": "neutral",
    },
    "sugarcane": {
        "en": "Sugarcane", "hi": "Ganna", "pa": "Ganna",
        "water_mm": 2000, "temp_min": 25, "temp_max": 38,
        "ph_min": 6.5, "ph_max": 7.5, "rainfall_min": 800,
        "ndvi_min": 0.6, "ndvi_max": 0.95, "rainfall_ideal": 1200,
        "season": "annual", "duration_days": 365,
        "yield_qha": "550-750", "income_rs": 130000, "income_range": "1,00,000-1,60,000",
        "cost_rs": 70000, "cost_range": "60,000-85,000",
        "zones": ["Trans-Ganga Plains", "Central Plains"],
        "water_stress": "very_high", "carbon_footprint": "high",
        "predecessor": ["wheat", "mustard"],
        "soil_types": ["loam", "clay_loam"],
        "groundwater_depletion_mm": 1400,
        "labor_hours": 200, "market_demand": "high",
        "storage": False, "insurance": False,
        "govt_support": "FRP ₹315/quintal",
        "soil_benefit": "neutral",
    },
    "groundnut": {
        "en": "Groundnut", "hi": "Moongfali", "pa": "Moongfali",
        "water_mm": 500, "temp_min": 25, "temp_max": 35,
        "ph_min": 6.0, "ph_max": 7.0, "rainfall_min": 350,
        "ndvi_min": 0.4, "ndvi_max": 0.8, "rainfall_ideal": 500,
        "season": "kharif", "duration_days": 110,
        "yield_qha": "18-25", "income_rs": 68000, "income_range": "55,000-82,000",
        "cost_rs": 16000, "cost_range": "13,000-20,000",
        "zones": ["Western Plains", "Central Plains"],
        "water_stress": "moderate", "carbon_footprint": "low",
        "predecessor": ["wheat"],
        "soil_types": ["sandy_loam", "loam"],
        "groundwater_depletion_mm": 280,
        "labor_hours": 55, "market_demand": "high",
        "storage": True, "insurance": True,
        "govt_support": "MSP ₹5,550/quintal",
        "soil_benefit": "improves",
    },
}

ZONE_CHARS = {
    "Sub-Mountain Tract": {"rainfall_mm": 1200, "temp_avg": 24.5, "soil_depth": 100,
        "soil_types": ["sandy_loam", "loam"], "water": "moderate_to_high"},
    "Central Plains": {"rainfall_mm": 700, "temp_avg": 25.8, "soil_depth": 150,
        "soil_types": ["alluvial", "loam", "clay_loam"], "water": "moderate"},
    "Western Plains": {"rainfall_mm": 400, "temp_avg": 26.2, "soil_depth": 80,
        "soil_types": ["sandy", "sandy_loam"], "water": "low"},
    "Trans-Ganga Plains": {"rainfall_mm": 650, "temp_avg": 25.0, "soil_depth": 130,
        "soil_types": ["alluvial", "loam"], "water": "moderate"},
    "Kandi": {"rainfall_mm": 1000, "temp_avg": 23.5, "soil_depth": 50,
        "soil_types": ["gravelly", "sandy_loam"], "water": "low"},
}


class CropRecommendationEngine:
    """AI crop recommendation with profit, water, and sustainability analysis."""

    def __init__(self):
        self.month = datetime.now().month

    def get_recommendations(
        self,
        district: str,
        zone: str,
        soil_ph: float = 7.0,
        soil_type: str = "loam",
        water_available: str = "moderate",
        season: str = "auto",
        previous_crop: Optional[str] = None,
        language: str = "en",
        soil_moisture: float = 0.25,
        temperature: float = 25.0,
        ndvi: float = 0.4,
        rainfall_mm: float = 600,
    ) -> List[CropRecommendation]:
        if season == "auto":
            season = self._get_current_season()

        zone_chars = ZONE_CHARS.get(zone, ZONE_CHARS["Central Plains"])
        scored = []

        for crop_name, cd in PUNJAB_CROP_DB.items():
            if cd["season"] != season and cd["season"] != "annual":
                continue

            score = self._score(cd, zone_chars, soil_ph, water_available,
                                previous_crop, soil_moisture, temperature, ndvi, rainfall_mm)
            if score > 0.25:
                scored.append((crop_name, cd, score))

        scored.sort(key=lambda x: x[2], reverse=True)

        recs = []
        for crop_name, cd, score in scored[:8]:
            local = cd.get(language, cd["en"])
            profit = cd["income_rs"] - cd["cost_rs"]
            margin = (profit / cd["income_rs"] * 100) if cd["income_rs"] else 0
            water_prod = cd["income_rs"] / cd["water_mm"] if cd["water_mm"] else 0

            gw = cd.get("groundwater_depletion_mm", 0)
            gw_label = self._gw_label(gw)
            sust = self._sustainability_score(cd, score, gw)

            recs.append(CropRecommendation(
                crop_name=cd["en"],
                crop_name_local=local,
                confidence=round(score, 2),
                reason=self._reason(cd, score, zone, water_available),
                water_requirement_mm=cd["water_mm"],
                expected_yield=f"{cd['yield_qha']} q/ha",
                expected_income_rs=cd["income_rs"],
                income_range_rs=cd["income_range"],
                sowing_period=self._sowing(cd["season"]),
                harvesting_period=self._harvesting(cd["season"], cd["duration_days"]),
                zone_suitability="High" if score > 0.7 else ("Moderate" if score > 0.5 else "Low"),
                irrigation_needed=cd["water_mm"] > 600,
                input_cost_rs=cd["cost_rs"],
                input_cost_range=cd["cost_range"],
                profit_per_hectare_rs=profit,
                profit_margin_pct=round(margin, 1),
                groundwater_impact=gw_label,
                groundwater_depletion_mm=gw,
                water_productivity=round(water_prod, 1),
                sustainability_score=round(sust, 1),
                carbon_footprint=cd.get("carbon_footprint", "medium"),
                soil_benefit=cd.get("soil_benefit", "neutral"),
                labor_hours_per_ha=cd.get("labor_hours", 50),
                market_demand=cd.get("market_demand", "moderate"),
                storage_required=cd.get("storage", True),
                insurance_available=cd.get("insurance", True),
                government_support=cd.get("govt_support", ""),
            ))
        return recs

    def _score(self, cd, zone_chars, soil_ph, water, prev, sm, temp, ndvi, rainfall):
        s = 0.0

        # 1. Water availability vs crop need (0.15)
        w_map = {"low": 0, "moderate": 1, "high": 2, "moderate_to_high": 1.5}
        wl = w_map.get(water, 1)
        ws_map = {"low": 2, "medium": 1, "high": 0.5, "very_high": 0}
        cw = ws_map.get(cd["water_stress"], 1)
        s += 0.15 * min(wl / max(cw, 0.1), 1.0)

        # 2. Soil pH (0.10)
        if cd["ph_min"] <= soil_ph <= cd["ph_max"]:
            s += 0.10
        elif abs(soil_ph - (cd["ph_min"] + cd["ph_max"]) / 2) < 1.0:
            s += 0.05

        # 3. Temperature — real RS data (0.15)
        if cd["temp_min"] <= temp <= cd["temp_max"]:
            s += 0.15
        elif abs(temp - (cd["temp_min"] + cd["temp_max"]) / 2) < 5:
            s += 0.07

        # 4. Previous crop rotation (0.10)
        if prev and prev.lower() in [p.lower() for p in cd.get("predecessor", [])]:
            s += 0.10
        elif prev:
            s += 0.03

        # 5. NDVI — vegetation health from satellite (0.10)
        ndvi_min = cd.get("ndvi_min", 0.2)
        ndvi_max = cd.get("ndvi_max", 0.9)
        if ndvi_min <= ndvi <= ndvi_max:
            s += 0.10
        elif abs(ndvi - (ndvi_min + ndvi_max) / 2) < 0.15:
            s += 0.05
        # Bonus: high NDVI means good soil moisture — helps water-hungry crops
        if ndvi > 0.6 and cd["water_stress"] in ["low", "medium"]:
            s += 0.05

        # 6. Soil moisture — real RS data (0.10)
        # sm is 0-1 (volumetric). Crops needing more water score higher with wet soil
        sm_pct = sm * 100  # convert to percentage
        water_need_map = {"low": 30, "medium": 50, "high": 70, "very_high": 85}
        ideal_sm = water_need_map.get(cd["water_stress"], 50)
        sm_diff = abs(sm_pct - ideal_sm)
        if sm_diff < 15:
            s += 0.10
        elif sm_diff < 30:
            s += 0.05

        # 7. Rainfall (0.10)
        rain_min = cd.get("rainfall_min", 200)
        rain_ideal = cd.get("rainfall_ideal", rain_min * 1.5)
        if rainfall >= rain_ideal:
            s += 0.10
        elif rainfall >= rain_min:
            s += 0.06
        else:
            s += 0.02

        # 8. Base suitability (0.05)
        s += 0.05

        return min(s, 1.0)

    def _gw_label(self, gw_mm):
        if gw_mm < 200: return "very_low"
        if gw_mm < 400: return "low"
        if gw_mm < 700: return "moderate"
        if gw_mm < 1200: return "high"
        return "very_high"

    def _sustainability_score(self, cd, confidence, gw):
        score = confidence * 40
        if cd["water_stress"] in ["low"]: score += 20
        elif cd["water_stress"] == "medium": score += 12
        elif cd["water_stress"] == "high": score += 5
        if cd.get("soil_benefit") == "improves": score += 15
        elif cd.get("soil_benefit") == "neutral": score += 8
        if gw < 300: score += 15
        elif gw < 600: score += 8
        if cd["carbon_footprint"] == "low": score += 10
        return min(score, 100)

    def _reason(self, cd, score, zone, water):
        parts = []
        if score > 0.7:
            parts.append("Highly suitable for your location")
        if cd["water_stress"] in ["low", "medium"]:
            parts.append(f"Low water use ({cd['water_mm']}mm) saves groundwater")
        profit = cd["income_rs"] - cd["cost_rs"]
        parts.append(f"Net profit ~Rs {profit:,}/ha")
        if cd.get("soil_benefit") == "improves":
            parts.append("Improves soil health via nitrogen fixation")
        if cd["carbon_footprint"] == "low":
            parts.append("Low carbon footprint")
        return ". ".join(parts) + "."

    def _sowing(self, season):
        return {"kharif": "June-July", "rabi": "Oct-Nov", "zaid": "Mar-Apr", "annual": "Year-round"}.get(season, "Varies")

    def _harvesting(self, season, days):
        if season == "kharif": return "Oct-Nov"
        if season == "rabi": return "Mar-Apr"
        if season == "zaid": return "Jun-Jul"
        return f"After ~{days} days"

    def _get_current_season(self):
        if 4 <= self.month <= 6: return "zaid"
        if 7 <= self.month <= 10: return "kharif"
        return "rabi"
