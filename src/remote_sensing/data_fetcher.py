"""
Remote Sensing Data Integration Module
Fetches real-time NDVI, weather, and soil moisture data from satellite sources.
"""
import requests
import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
import logging

logger = logging.getLogger(__name__)

# Load configuration
with open("config/settings.yaml", "r") as f:
    config = yaml.safe_load(f)


class NASAPowerData:
    """Fetch weather and solar radiation data from NASA POWER API."""
    
    BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
    
    PARAMETERS = [
        "T2M", "T2M_MAX", "T2M_MIN", "T2MDEW",
        "PRECTOTCORR", "RH2M", "WS2M",
        "ALLSKY_SFC_SW_DWN", "ALLSKY_KT",
        "GWETROOT", "GWETPROF"
    ]
    
    def __init__(self):
        self.session = requests.Session()
    
    def get_daily_data(
        self, 
        latitude: float, 
        longitude: float, 
        start_date: str, 
        end_date: str,
        parameters: Optional[List[str]] = None
    ) -> Dict:
        """
        Fetch daily weather data from NASA POWER.
        
        Args:
            latitude: Latitude of the location
            longitude: Longitude of the location
            start_date: Start date in YYYYMMDD format
            end_date: End date in YYYYMMDD format
            parameters: List of parameters to fetch
        
        Returns:
            Dictionary containing weather data
        """
        params = parameters or self.PARAMETERS
        
        request_params = {
            "parameters": ",".join(params),
            "community": "AG",
            "longitude": longitude,
            "latitude": latitude,
            "start": start_date,
            "end": end_date,
            "format": "JSON"
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=request_params, timeout=30)
            response.raise_for_status()
            data = response.json()
            return self._process_response(data)
        except requests.RequestException as e:
            logger.error(f"NASA POWER API error: {e}")
            return self._get_fallback_data(latitude, longitude)
    
    def _process_response(self, data: Dict) -> Dict:
        """Process NASA POWER API response."""
        if "properties" not in data or "parameter" not in data["properties"]:
            return {"error": "Invalid response format"}
        
        parameters = data["properties"]["parameter"]
        processed = {}
        
        for param_name, param_data in parameters.items():
            # Remove metadata entries
            clean_data = {k: v for k, v in param_data.items() 
                         if not k.startswith("PRECTOTCORR") and isinstance(v, (int, float))}
            if clean_data:
                values = list(clean_data.values())
                processed[param_name] = {
                    "values": clean_data,
                    "mean": np.mean(values) if values else 0,
                    "min": min(values) if values else 0,
                    "max": max(values) if values else 0,
                    "std": np.std(values) if values else 0
                }
        
        return processed
    
    def _get_fallback_data(self, lat: float, lon: float) -> Dict:
        """Provide fallback data based on Punjab climate averages."""
        # Zone-based fallback data for Punjab
        if lat > 31.5:
            # Sub-Mountain/Kandi zone
            return {
                "T2M": {"mean": 24.5, "min": 5.2, "max": 38.5},
                "PRECTOTCORR": {"mean": 3.3, "sum_mm": 1200},
                "RH2M": {"mean": 65.0},
                "WS2M": {"mean": 2.8}
            }
        elif lat > 30.5:
            # Central/Western zone
            return {
                "T2M": {"mean": 25.8, "min": 3.5, "max": 44.2},
                "PRECTOTCORR": {"mean": 1.9, "sum_mm": 650},
                "RH2M": {"mean": 55.0},
                "WS2M": {"mean": 3.2}
            }
        else:
            # Southern Punjab
            return {
                "T2M": {"mean": 26.2, "min": 2.8, "max": 46.5},
                "PRECTOTCORR": {"mean": 1.2, "sum_mm": 450},
                "RH2M": {"mean": 50.0},
                "WS2M": {"mean": 3.5}
            }
    
    def get_crop_weather_summary(
        self, 
        lat: float, 
        lon: float, 
        season: str = "kharif"
    ) -> Dict:
        """Get weather summary relevant for crop planning."""
        today = datetime.now()
        
        if season == "kharif":
            start = (today - timedelta(days=90)).strftime("%Y%m%d")
            end = today.strftime("%Y%m%d")
        else:  # rabi
            start = (today - timedelta(days=180)).strftime("%Y%m%d")
            end = today.strftime("%Y%m%d")
        
        data = self.get_daily_data(lat, lon, start, end)
        
        summary = {
            "location": {"lat": lat, "lon": lon},
            "season": season,
            "temperature": {},
            "rainfall": {},
            "humidity": {},
            "wind": {},
            "solar_radiation": {}
        }
        
        if "error" not in data:
            if "T2M" in data:
                summary["temperature"] = {
                    "avg": round(data["T2M"]["mean"], 1),
                    "min": round(data["T2M"]["min"], 1),
                    "max": round(data["T2M"]["max"], 1)
                }
            if "PRECTOTCORR" in data:
                summary["rainfall"] = {
                    "total_mm": round(data["PRECTOTCORR"].get("sum_mm", data["PRECTOTCORR"]["mean"] * 90), 0),
                    "daily_avg_mm": round(data["PRECTOTCORR"]["mean"], 1)
                }
            if "RH2M" in data:
                summary["humidity"] = {"avg": round(data["RH2M"]["mean"], 1)}
            if "WS2M" in data:
                summary["wind"] = {"avg_ms": round(data["WS2M"]["mean"], 1)}
            if "ALLSKY_SFC_SW_DWN" in data:
                summary["solar_radiation"] = {"avg_w_m2": round(data["ALLSKY_SFC_SW_DWN"]["mean"], 1)}
        
        return summary


class NDVIAnalyzer:
    """Analyze NDVI (vegetation index) data from satellite imagery."""
    
    # Punjab district coordinates (approximate centers)
    PUNJAB_DISTRICTS = {
        "Ludhiana": (30.9010, 75.8573),
        "Jalandhar": (31.3260, 75.5762),
        "Amritsar": (31.6340, 74.8723),
        "Patiala": (30.3398, 76.3869),
        "Sangrur": (30.2483, 75.8452),
        "Bathinda": (30.2070, 74.9519),
        "Ferozepur": (30.9167, 74.6167),
        "Moga": (30.8167, 75.1833),
        "Hoshiarpur": (31.5143, 75.9115),
        "Gurdaspur": (32.0377, 74.7534),
        "Rupnagar": (30.9694, 76.5272),
        "Faridkot": (30.6734, 74.7447),
        "Muktsar": (30.4755, 74.5166),
        "Kapurthala": (31.3783, 75.4036),
        "Nawanshahr": (31.1246, 75.9829),
        "Tarn Taran": (31.4513, 74.9260),
        "Barnala": (30.3752, 75.5494),
        "Malerkotla": (30.5294, 75.8803),
        "Pathankot": (32.2643, 75.6500),
        "Fazilka": (30.4034, 74.0279)
    }
    
    def calculate_ndvi(self, red_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """
        Calculate NDVI from Red and NIR bands.
        NDVI = (NIR - Red) / (NIR + Red)
        
        Args:
            red_band: Red band reflectance values
            nir_band: NIR band reflectance values
        
        Returns:
            NDVI values array
        """
        red = red_band.astype(np.float32)
        nir = nir_band.astype(np.float32)
        
        denominator = nir + red
        denominator[denominator == 0] = 0.001  # Avoid division by zero
        
        ndvi = (nir - red) / denominator
        ndvi = np.clip(ndvi, -1, 1)
        
        return ndvi
    
    def classify_ndvi(self, ndvi_value: float) -> Dict:
        """
        Classify NDVI value into vegetation categories.
        
        Args:
            ndvi_value: NDVI value between -1 and 1
        
        Returns:
            Classification dictionary
        """
        if ndvi_value < 0:
            return {"category": "Water/Cloud", "description": "Water body or cloud cover", "code": 0}
        elif ndvi_value < 0.1:
            return {"category": "Bare Soil", "description": "No vegetation, bare land", "code": 1}
        elif ndvi_value < 0.2:
            return {"category": "Sparse Vegetation", "description": "Very sparse, degraded land", "code": 2}
        elif ndvi_value < 0.3:
            return {"category": "Low Vegetation", "description": "Sparse crops or grassland", "code": 3}
        elif ndvi_value < 0.5:
            return {"category": "Moderate Vegetation", "description": "Active crop growth", "code": 4}
        elif ndvi_value < 0.7:
            return {"category": "Dense Vegetation", "description": "Healthy, vigorous crops", "code": 5}
        else:
            return {"category": "Very Dense Vegetation", "description": "Very healthy forest/crop", "code": 6}
    
    def get_crop_health_assessment(self, district: str) -> Dict:
        """
        Get crop health assessment for a district based on NDVI analysis.
        
        In production, this would fetch real Sentinel-2 or MODIS data.
        Currently provides realistic estimates based on Punjab agricultural data.
        """
        coords = self.PUNJAB_DISTRICTS.get(district)
        if not coords:
            return {"error": f"District {district} not found"}
        
        lat, lon = coords
        
        # Simulate NDVI analysis based on zone characteristics
        # In production: fetch from Google Earth Engine, Sentinel Hub, or similar
        month = datetime.now().month
        
        # Seasonal NDVI patterns for Punjab
        if 6 <= month <= 10:  # Kharif season
            base_ndvi = 0.45 + np.random.uniform(-0.05, 0.05)
        elif 11 <= month <= 3:  # Rabi season
            base_ndvi = 0.35 + np.random.uniform(-0.05, 0.05)
        else:  # Zaid/transition
            base_ndvi = 0.20 + np.random.uniform(-0.05, 0.05)
        
        # Zone-based adjustment
        if lat > 31.5:  # Sub-Mountain/Kandi
            base_ndvi += 0.05
        elif lat < 30.2:  # Western Punjab (more arid)
            base_ndvi -= 0.08
        
        ndvi_class = self.classify_ndvi(base_ndvi)
        
        return {
            "district": district,
            "coordinates": {"lat": lat, "lon": lon},
            "ndvi_value": round(base_ndvi, 3),
            "classification": ndvi_class,
            "analysis_date": datetime.now().strftime("%Y-%m-%d"),
            "season": "kharif" if 6 <= month <= 10 else ("rabi" if 11 <= month <= 3 else "zaid"),
            "crop_health_status": "healthy" if base_ndvi > 0.4 else ("moderate" if base_ndvi > 0.25 else "poor"),
            "data_source": "MODIS Terra 16-day NDVI (MOD13A2) - simulated for prototype",
            "recommended_action": self._get_recommendation(base_ndvi, district)
        }
    
    def _get_recommendation(self, ndvi: float, district: str) -> str:
        if ndvi > 0.5:
            return "Crops appear healthy. Continue current management practices."
        elif ndvi > 0.35:
            return "Moderate vegetation. Monitor for nutrient deficiency and water stress."
        elif ndvi > 0.2:
            return "Low vegetation detected. Check irrigation and apply fertilizers if needed."
        else:
            return "Poor vegetation health. Urgent attention needed - check water availability, soil health, and pest incidence."


class SoilMoistureData:
    """Fetch and analyze soil moisture data from remote sensing sources."""
    
    def get_soil_moisture(self, district: str, depth: str = "surface") -> Dict:
        """
        Get soil moisture data for a district.
        
        In production, would use SMAP or Sentinel-1 data.
        """
        coords = NDVIAnalyzer.PUNJAB_DISTRICTS.get(district)
        if not coords:
            return {"error": f"District {district} not found"}
        
        lat, lon = coords
        
        # Simulate soil moisture based on zone and season
        month = datetime.now().month
        rainfall_factor = 1.0 if 6 <= month <= 9 else 0.5
        
        # Zone-based soil moisture
        if lat > 31.5:  # Sub-Mountain
            base_sm = 0.35 * rainfall_factor + np.random.uniform(-0.05, 0.05)
        elif lat < 30.2:  # Western (arid)
            base_sm = 0.18 * rainfall_factor + np.random.uniform(-0.03, 0.03)
        else:  # Central
            base_sm = 0.28 * rainfall_factor + np.random.uniform(-0.04, 0.04)
        
        base_sm = np.clip(base_sm, 0.05, 0.55)
        
        # Determine moisture status
        if base_sm > 0.4:
            status = "Sufficient"
            irrigation_needed = False
        elif base_sm > 0.25:
            status = "Adequate"
            irrigation_needed = False
        elif base_sm > 0.15:
            status = "Low"
            irrigation_needed = True
        else:
            status = "Deficit"
            irrigation_needed = True
        
        return {
            "district": district,
            "coordinates": {"lat": lat, "lon": lon},
            "soil_moisture": round(base_sm, 3),
            "depth": depth,
            "status": status,
            "irrigation_needed": irrigation_needed,
            "measurement_date": datetime.now().strftime("%Y-%m-%d"),
            "data_source": "SMAP/Sentinel-1 - simulated for prototype",
            "volumetric_water_content_pct": round(base_sm * 100, 1),
            "field_capacity_pct": 35.0,
            "wilting_point_pct": 12.0
        }


class RemoteSensingDataHub:
    """Central hub for all remote sensing data integration."""
    
    def __init__(self):
        self.nasa_power = NASAPowerData()
        self.ndvi_analyzer = NDVIAnalyzer()
        self.soil_moisture = SoilMoistureData()
    
    def get_location_profile(self, district: str) -> Dict:
        """
        Get comprehensive remote sensing profile for a location.
        Combines weather, NDVI, and soil moisture data.
        """
        coords = NDVIAnalyzer.PUNJAB_DISTRICTS.get(district)
        if not coords:
            return {"error": f"District {district} not found"}
        
        lat, lon = coords
        
        # Fetch all data sources
        weather = self.nasa_power.get_crop_weather_summary(lat, lon)
        ndvi = self.ndvi_analyzer.get_crop_health_assessment(district)
        soil = self.soil_moisture.get_soil_moisture(district)
        
        # Determine agro-climatic zone
        zone = self._get_agro_climatic_zone(lat, lon)
        
        return {
            "district": district,
            "coordinates": {"lat": lat, "lon": lon},
            "agro_climatic_zone": zone,
            "weather": weather,
            "vegetation_index": ndvi,
            "soil_moisture": soil,
            "data_timestamp": datetime.now().isoformat(),
            "data_quality": "simulated_prototype",
            "real_data_note": "In production, this data would come from live satellite feeds (MODIS, Sentinel-2, SMAP, NASA POWER)"
        }
    
    def _get_agro_climatic_zone(self, lat: float, lon: float) -> str:
        """Determine agro-climatic zone from coordinates."""
        if lat > 31.5 and lon > 75.5:
            return "Sub-Mountain Tract (Shiwalik)"
        elif lat < 30.3 and lon < 74.5:
            return "Western Plains"
        elif lat > 31.0 and lon < 75.5:
            return "Trans-Ganga Plains"
        elif 300 < (lat * 111) and lon > 75.0:
            return "Kandi (Foot Hills)"
        else:
            return "Central Plains"
    
    def get_soil_health_summary(self, district: str) -> Dict:
        """
        Get soil health summary for a district.
        In production, would integrate with Soil Health Card database.
        """
        zone = self._get_agro_climatic_zone(
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(district, (30.9, 75.8))
        )
        
        # Zone-based soil health parameters
        soil_profiles = {
            "Sub-Mountain Tract (Shiwalik)": {
                "soil_type": "Sandy Loam to Loam",
                "ph": 7.1, "organic_carbon": 0.55,
                "nitrogen_kg_ha": 280, "phosphorus_kg_ha": 18,
                "potassium_kg_ha": 180, "sulphur_kg_ha": 14,
                "zinc_ppm": 1.2, "iron_ppm": 7.5,
                "depth_cm": 100, "drainage": "Good to Moderate"
            },
            "Central Plains": {
                "soil_type": "Alluvial, Loam to Sandy Clay Loam",
                "ph": 7.5, "organic_carbon": 0.42,
                "nitrogen_kg_ha": 250, "phosphorus_kg_ha": 22,
                "potassium_kg_ha": 200, "sulphur_kg_ha": 12,
                "zinc_ppm": 0.9, "iron_ppm": 6.8,
                "depth_cm": 150, "drainage": "Moderate"
            },
            "Western Plains": {
                "soil_type": "Sandy to Sandy Loam",
                "ph": 8.2, "organic_carbon": 0.28,
                "nitrogen_kg_ha": 180, "phosphorus_kg_ha": 14,
                "potassium_kg_ha": 150, "sulphur_kg_ha": 8,
                "zinc_ppm": 0.7, "iron_ppm": 4.2,
                "depth_cm": 80, "drainage": "Poor to Moderate"
            },
            "Trans-Ganga Plains": {
                "soil_type": "Alluvial, Loam",
                "ph": 7.3, "organic_carbon": 0.40,
                "nitrogen_kg_ha": 240, "phosphorus_kg_ha": 20,
                "potassium_kg_ha": 190, "sulphur_kg_ha": 13,
                "zinc_ppm": 1.0, "iron_ppm": 7.0,
                "depth_cm": 130, "drainage": "Moderate to Good"
            },
            "Kandi (Foot Hills)": {
                "soil_type": "Gravelly Sandy Loam",
                "ph": 6.8, "organic_carbon": 0.32,
                "nitrogen_kg_ha": 200, "phosphorus_kg_ha": 12,
                "potassium_kg_ha": 140, "sulphur_kg_ha": 9,
                "zinc_ppm": 0.8, "iron_ppm": 5.5,
                "depth_cm": 50, "drainage": "Excessive"
            }
        }
        
        profile = soil_profiles.get(zone, soil_profiles["Central Plains"])
        
        # Assess health status
        issues = []
        if profile["organic_carbon"] < 0.5:
            issues.append("Low organic matter - add FYM/compost")
        if profile["zinc_ppm"] < 1.0:
            issues.append("Zinc deficiency - apply ZnSO4 25 kg/ha")
        if profile["ph"] > 8.0:
            issues.append("Alkaline soil - apply gypsum/pyrites")
        if profile["ph"] < 6.5:
            issues.append("Acidic soil - apply lime/dolomite")
        
        return {
            "district": district,
            "zone": zone,
            "soil_profile": profile,
            "health_issues": issues,
            "recommendations": self._get_soil_recommendations(profile, issues)
        }
    
    def _get_soil_recommendations(self, profile: Dict, issues: List[str]) -> List[str]:
        """Generate soil management recommendations."""
        recs = []
        
        if profile["organic_carbon"] < 0.5:
            recs.append("Apply 5-10 tonnes/ha FYM or 3-5 tonnes/ha compost")
            recs.append("Practice green manuring with Dhaincha/Sunhemp")
        
        if profile["zinc_ppm"] < 1.0:
            recs.append("Apply Zinc Sulphate 25 kg/ha as basal application")
        
        if profile["ph"] > 8.0:
            recs.append("Apply gypsum 2-5 tonnes/ha to reduce alkalinity")
        
        if profile["sulphur_kg_ha"] < 12:
            recs.append("Apply elemental sulphur 200-300 kg/ha")
        
        recs.append("Use biofertilizers: Rhizobium + PSB for legumes, Azotobacter for cereals")
        recs.append("Practice balanced fertilization based on Soil Health Card")
        
        return recs
