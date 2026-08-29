"""
Punjab Farmer Advisory System - FastAPI Backend v2
Full AI integration with profit analysis, groundwater impact, and remote sensing.
"""
import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag.rag_pipeline import RAGPipeline
from src.remote_sensing.data_fetcher import RemoteSensingDataHub, NDVIAnalyzer
from src.crop_recommendation.recommender import CropRecommendationEngine
from src.multilingual.language_handler import MultilingualHandler
from src.llm.generator import LLMGenerator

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
        "llm_generator": LLMGenerator(
            provider="openai", model="gpt-3.5-turbo",
            temperature=0.3, max_tokens=1024,
        ),
    }
    logger.info("AI system ready.")
    return _system


@asynccontextmanager
async def lifespan(app_instance):
    get_system()
    yield


app = FastAPI(
    title="Punjab Farmer Advisory System",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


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


class RSRequest(BaseModel):
    district: str = "Ludhiana"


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
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(req.district, (30.9, 75.8))
        )
        recs = s["crop_recommender"].get_recommendations(
            district=req.district, zone=zone,
            soil_ph=req.soil_ph, water_available=req.water_available,
            season=req.season, previous_crop=req.previous_crop or None,
            language=lang,
        )
        recs_data = [_rec_to_dict(r) for r in recs]

    formatted = lh.format_response(answer, sources, lang)
    ms = round((time.time() - t0) * 1000, 1)

    return {
        "answer": formatted, "raw_answer": answer,
        "sources": sources, "language": lang,
        "intent": intent, "response_time_ms": ms,
        "recommendations": recs_data,
    }


def _rec_to_dict(r):
    return {
        "crop": r.crop_name, "crop_local": r.crop_name_local,
        "confidence": r.confidence, "reason": r.reason,
        "water_mm": r.water_requirement_mm,
        "yield": r.expected_yield,
        "income": f"Rs {r.expected_income_rs:,}",
        "income_range": r.income_range_rs,
        "cost": f"Rs {r.input_cost_rs:,}",
        "cost_range": r.input_cost_range,
        "profit": f"Rs {r.profit_per_hectare_rs:,}/ha",
        "profit_rs": r.profit_per_hectare_rs,
        "profit_margin": f"{r.profit_margin_pct}%",
        "gw_impact": r.groundwater_impact,
        "gw_depletion_mm": r.groundwater_depletion_mm,
        "water_productivity": f"Rs {r.water_productivity}/mm",
        "sustainability": r.sustainability_score,
        "carbon": r.carbon_footprint,
        "soil_benefit": r.soil_benefit,
        "labor_hours": r.labor_hours_per_ha,
        "market_demand": r.market_demand,
        "sowing": r.sowing_period, "harvesting": r.harvesting_period,
        "irrigation": r.irrigation_needed,
        "govt_support": r.government_support,
    }


# ── Routes ──
@app.get("/")
async def root():
    return FileResponse("app/index.html")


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
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(req.district, (30.9, 75.8))
        )
    recs = s["crop_recommender"].get_recommendations(
        district=req.district, zone=zone,
        soil_ph=req.soil_ph, water_available=req.water_available,
        season=req.season, language=req.language,
        ndvi=req.ndvi, temperature=req.temperature, rainfall_mm=req.rainfall_mm,
    )
    return {
        "district": req.district, "zone": zone,
        "recommendations": [_rec_to_dict(r) for r in recs],
    }


@app.post("/api/remote-sensing")
async def api_rs(req: RSRequest):
    return get_system()["remote_sensing"].get_location_profile(req.district)


@app.post("/api/soil-health")
async def api_soil(req: RSRequest):
    return get_system()["remote_sensing"].get_soil_health_summary(req.district)


@app.get("/api/districts")
async def api_districts():
    return {"districts": list(NDVIAnalyzer.PUNJAB_DISTRICTS.keys())}


class SetKeyRequest(BaseModel):
    provider: str
    key: str


@app.post("/api/set-key")
async def api_set_key(req: SetKeyRequest):
    """Set API key at runtime and save to .env file."""
    env_map = {"groq": "GROQ_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
               "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
    env_var = env_map.get(req.provider)
    if not env_var:
        raise HTTPException(400, f"Unknown provider: {req.provider}")

    # Set in environment
    os.environ[env_var] = req.key

    # Save to .env file
    env_path = ".env"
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

    # Update the LLM generator
    s = get_system()
    if req.provider == "groq":
        s["llm_generator"].groq.api_key = req.key
    elif req.provider == "deepseek":
        s["llm_generator"].deepseek.api_key = req.key
    elif req.provider == "gemini":
        s["llm_generator"].gemini.api_key = req.key

    return {"status": "ok", "provider": req.provider}


@app.get("/api/ai-status")
async def api_ai_status():
    """Check which AI provider is active."""
    s = get_system()
    llm = s["llm_generator"]
    providers = []
    if llm.groq.api_key:
        providers.append("Groq/Llama-3.1-70B")
    if llm.deepseek.api_key:
        providers.append("DeepSeek")
    if llm.gemini.api_key:
        providers.append("Gemini")
    if not providers:
        providers.append("Offline (no API keys)")
    return {"providers": providers, "model": providers[0]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
