"""
Punjab Farmer Advisory System — Backend API Server
Run: python server.py
API: http://127.0.0.1:8000
Docs: http://127.0.0.1:8000/docs
"""
import os, sys, time, logging
from contextlib import asynccontextmanager
from typing import Dict, Optional

import requests as http_requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag.rag_pipeline import RAGPipeline
from src.remote_sensing.data_fetcher import RemoteSensingDataHub, NDVIAnalyzer
from src.crop_recommendation.recommender import CropRecommendationEngine
from src.multilingual.language_handler import MultilingualHandler
from src.llm.generator import LLMGenerator
from src.remote_sensing.markets import get_nearby_markets, get_market_summary, MSP_PRICES, MARKET_PRICES
from src.chat.chat_store import ChatStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_system: Dict = {}


def get_system() -> Dict:
    global _system
    if _system:
        return _system
    logger.info("Initializing AI system...")
    rag = RAGPipeline(
        knowledge_base_path="knowledge_base",
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size=512, chunk_overlap=50, top_k=5,
    )
    rag.initialize(force_rebuild=False)
    _system = {
        "rag": rag,
        "remote_sensing": RemoteSensingDataHub(),
        "crop_recommender": CropRecommendationEngine(),
        "language_handler": MultilingualHandler(),
        "llm_generator": LLMGenerator(),
    }
    logger.info("AI system ready.")
    return _system


@asynccontextmanager
async def lifespan(app_instance):
    get_system()
    yield


app = FastAPI(title="Punjab Farmer Advisory API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Models ──
class QueryRequest(BaseModel):
    query: str
    language: str = "auto"
    district: str = "Ludhiana"
    soil_ph: float = 7.0
    water_available: str = "moderate"
    season: str = "auto"
    previous_crop: str = ""

class CropRecRequest(BaseModel):
    district: str = "Ludhiana"
    zone: str = "auto"
    soil_ph: float = 7.0
    water_available: str = "moderate"
    season: str = "auto"
    language: str = "en"
    ndvi: float = 0.4
    temperature: float = 25.0
    rainfall_mm: float = 600
    soil_moisture: float = 0.25

class RSRequest(BaseModel):
    district: str = "Ludhiana"

class SetKeyRequest(BaseModel):
    provider: str
    key: str


# ── Helpers ──
def _rec_to_dict(r):
    return {
        "crop": r.crop_name, "crop_local": r.crop_name_local,
        "confidence": r.confidence, "reason": r.reason,
        "water_mm": r.water_requirement_mm, "yield": r.expected_yield,
        "income": f"Rs {r.expected_income_rs:,}", "income_range": r.income_range_rs,
        "cost": f"Rs {r.input_cost_rs:,}", "cost_range": r.input_cost_range,
        "profit": f"Rs {r.profit_per_hectare_rs:,}/ha", "profit_rs": r.profit_per_hectare_rs,
        "profit_margin": f"{r.profit_margin_pct}%",
        "gw_impact": r.groundwater_impact, "gw_depletion_mm": r.groundwater_depletion_mm,
        "water_productivity": f"Rs {r.water_productivity}/mm",
        "sustainability": r.sustainability_score, "carbon": r.carbon_footprint,
        "soil_benefit": r.soil_benefit, "labor_hours": r.labor_hours_per_ha,
        "market_demand": r.market_demand, "sowing": r.sowing_period,
        "harvesting": r.harvesting_period, "irrigation": r.irrigation_needed,
        "govt_support": r.government_support,
    }


def _process_query(req: QueryRequest) -> Dict:
    s = get_system()
    lh = s["language_handler"]
    t0 = time.time()
    lang = req.language
    if lang == "auto":
        lang = lh.detect_language(req.query).code
    intent = lh.detect_query_intent(req.query, lang)
    rag_result = s["rag"].query(req.query, k=5)
    context = rag_result["context"]
    sources = rag_result["sources"]
    sys_prompt = lh.get_system_prompt(lang, context)
    llm = s["llm_generator"].generate(
        query=req.query, context=context,
        system_prompt=sys_prompt, sources=sources, language=lang,
    )
    answer = llm.text
    is_rec = intent in ("crop_selection", "diversification")
    recs_data = []
    if is_rec and req.district:
        zone = s["remote_sensing"]._get_agro_climatic_zone(
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(req.district, (30.9, 75.8)))
        # Fetch real RS data for this district
        rs_profile = s["remote_sensing"].get_location_profile(req.district)
        rs_soil = rs_profile.get("soil_moisture", {}).get("soil_moisture", 0.25)
        rs_temp = rs_profile.get("weather", {}).get("temperature", {}).get("avg", 25.0)
        rs_rain = rs_profile.get("weather", {}).get("rainfall", {}).get("total_mm", 600)
        rs_ndvi = rs_profile.get("vegetation_index", {}).get("ndvi_value", 0.4)
        recs = s["crop_recommender"].get_recommendations(
            district=req.district, zone=zone, soil_ph=req.soil_ph,
            water_available=req.water_available, season=req.season,
            previous_crop=req.previous_crop or None, language=lang,
            ndvi=rs_ndvi, temperature=rs_temp, rainfall_mm=rs_rain, soil_moisture=rs_soil)
        recs_data = [_rec_to_dict(r) for r in recs]
    formatted = lh.format_response(answer, sources, lang)
    ms = round((time.time() - t0) * 1000, 1)
    return {"answer": formatted, "raw_answer": answer, "sources": sources,
            "language": lang, "intent": intent, "response_time_ms": ms,
            "recommendations": recs_data, "model": llm.model}


# ── Routes ──
FRONTEND_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "index.html")

@app.get("/", response_class=HTMLResponse)
async def root():
    if os.path.exists(FRONTEND_PATH):
        return FileResponse(FRONTEND_PATH, media_type="text/html")
    return HTMLResponse("<h1>Frontend not found</h1><p>Place index.html in frontend/ folder.</p>")

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/query")
async def api_query(req: QueryRequest):
    try:
        return _process_query(req)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/crop-recommendations")
async def api_crop_rec(req: CropRecRequest):
    s = get_system()
    zone = req.zone
    if not zone or zone == "auto":
        zone = s["remote_sensing"]._get_agro_climatic_zone(
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(req.district, (30.9, 75.8)))
    recs = s["crop_recommender"].get_recommendations(
        district=req.district, zone=zone, soil_ph=req.soil_ph,
        water_available=req.water_available, season=req.season,
        language=req.language, ndvi=req.ndvi, temperature=req.temperature,
        rainfall_mm=req.rainfall_mm, soil_moisture=req.soil_moisture / 100.0)
    return {"district": req.district, "zone": zone,
            "recommendations": [_rec_to_dict(r) for r in recs]}


@app.post("/api/remote-sensing")
async def api_rs(req: RSRequest):
    return get_system()["remote_sensing"].get_location_profile(req.district)


@app.post("/api/soil-health")
async def api_soil(req: RSRequest):
    return get_system()["remote_sensing"].get_soil_health_summary(req.district)


@app.get("/api/districts")
async def api_districts():
    return {"districts": list(NDVIAnalyzer.PUNJAB_DISTRICTS.keys())}


class MarketRequest(BaseModel):
    district: str = "Ludhiana"
    crop: str = None


@app.post("/api/nearby-markets")
async def api_nearby_markets(req: MarketRequest):
    return {"markets": get_nearby_markets(req.district, crop=req.crop, limit=8)}


@app.post("/api/market-summary")
async def api_market_summary(req: MarketRequest):
    return get_market_summary(req.district)


@app.get("/api/msp-prices")
async def api_msp():
    return {"msp": MSP_PRICES, "market_prices": MARKET_PRICES}


class ImageRequest(BaseModel):
    image_base64: str
    district: str = "Ludhiana"
    language: str = "en"
    question: str = ""


@app.post("/api/district-report")
async def api_district_report(req: RSRequest):
    """Get full soil + remote sensing report for a district."""
    s = get_system()
    rs = s["remote_sensing"]
    profile = rs.get_location_profile(req.district)
    soil = rs.get_soil_health_summary(req.district)
    # Get crop recommendations for this district
    zone = profile.get("agro_climatic_zone", "Central Plains")
    # Use real RS data for recommendations
    rs_ndvi = profile.get("vegetation_index", {}).get("ndvi_value", 0.4)
    rs_sm = profile.get("soil_moisture", {}).get("soil_moisture", 0.25)
    rs_temp = profile.get("weather", {}).get("temperature", {}).get("avg", 25.0)
    rs_rain = profile.get("weather", {}).get("rainfall", {}).get("total_mm", 600)
    recs = s["crop_recommender"].get_recommendations(
        district=req.district, zone=zone, soil_ph=soil.get("soil_profile", {}).get("ph", 7.0),
        water_available="moderate", season="auto", language="en",
        ndvi=rs_ndvi, temperature=rs_temp, rainfall_mm=rs_rain, soil_moisture=rs_sm)
    return {
        "district": req.district,
        "zone": zone,
        "coordinates": profile.get("coordinates"),
        "remote_sensing": {
            "ndvi": profile.get("vegetation_index", {}),
            "soil_moisture": profile.get("soil_moisture", {}),
            "weather": profile.get("weather", {}),
        },
        "soil_health": soil,
        "crops": [_rec_to_dict(r) for r in recs],
    }


@app.post("/api/analyze-image")
async def api_analyze_image(req: ImageRequest):
    """Analyze crop/soil image using Gemini Vision or Groq text fallback."""
    s = get_system()
    result = s["llm_generator"].analyze_image_with_vision(
        image_base64=req.image_base64,
        district=req.district,
        language=req.language,
        question=req.question,
    )
    return {"analysis": result.text, "model": result.model, "district": req.district}


@app.post("/api/set-key")
async def api_set_key(req: SetKeyRequest):
    env_map = {"groq": "GROQ_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
               "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
    env_var = env_map.get(req.provider)
    if not env_var:
        raise HTTPException(400, f"Unknown provider: {req.provider}")
    # Set in runtime env (properties read from here)
    os.environ[env_var] = req.key

    # Persist to .env file
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    lines = []
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            lines = f.readlines()
    found = False
    for i, line in enumerate(lines):
        if line.strip().startswith(f"{env_var}="):
            lines[i] = f"{env_var}={req.key}\n"
            found = True
            break
    if not found:
        lines.append(f"{env_var}={req.key}\n")
    with open(env_path, "w") as f:
        f.writelines(lines)

    return {"status": "ok", "provider": req.provider, "env_var": env_var}


import time as _time
_last_groq_ok = 0
_last_gemini_ok = 0

@app.get("/api/ai-status")
async def api_ai_status():
    global _last_groq_ok, _last_gemini_ok
    s = get_system()
    llm = s["llm_generator"]

    # Actually test Groq connectivity (quick ping)
    groq_ok = False
    groq_key = llm.groq.api_key
    groq_model = ""
    if groq_key:
        try:
            r = http_requests.get("https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {groq_key}"},
                timeout=5)
            groq_ok = r.status_code == 200
            if groq_ok:
                _last_groq_ok = _time.time()
                groq_model = llm.groq.working_model or "GPT-OSS-120B"
        except: pass

    # Test Gemini connectivity (lightweight — list models instead of generate)
    gemini_ok = False
    gemini_key = llm.gemini.api_key
    if gemini_key:
        try:
            r = http_requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}",
                timeout=5)
            gemini_ok = r.status_code == 200
            if gemini_ok: _last_gemini_ok = _time.time()
        except: pass

    online = groq_ok or gemini_ok
    if not online:
        if not groq_key and not gemini_key:
            model = "No API keys configured"
        elif not groq_ok and not gemini_ok:
            model = "APIs unreachable"
        else:
            model = "Offline"
    else:
        parts = []
        if groq_ok: parts.append(f"Groq/{groq_model}")
        if gemini_ok: parts.append("Gemini Vision")
        model = " + ".join(parts)

    return {
        "online": online,
        "model": model,
        "has_vision": gemini_ok,
        "groq": groq_ok,
        "gemini": gemini_ok,
        "groq_key_set": bool(groq_key),
        "gemini_key_set": bool(gemini_key),
        "timestamp": _time.time(),
    }


# ── Chat Persistence ──
chat_store = ChatStore()

class ChatSaveRequest(BaseModel):
    chat_id: str
    messages: list
    title: str = ""

@app.get("/api/chats")
def api_list_chats():
    return {"chats": chat_store.list_chats()}

@app.post("/api/chats")
def api_save_chat(req: ChatSaveRequest):
    ok = chat_store.save_chat(req.chat_id, req.messages, req.title)
    return {"ok": ok}

@app.get("/api/chats/{chat_id}")
def api_get_chat(chat_id: str):
    ch = chat_store.get_chat(chat_id)
    if not ch:
        raise HTTPException(404, "Chat not found")
    return ch

@app.delete("/api/chats/{chat_id}")
def api_delete_chat(chat_id: str):
    ok = chat_store.delete_chat(chat_id)
    return {"ok": ok}

@app.delete("/api/chats")
def api_delete_all_chats():
    ok = chat_store.delete_all()
    return {"ok": ok}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
