"""
Punjab Farmer Advisory System - Streamlit Application
AI-Based Multilingual Farmer Advisory System Using LLM and RAG
"""
import streamlit as st
import sys
import os
import time
import yaml
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.rag_pipeline import RAGPipeline
from src.rag.vector_store import VectorStoreManager
from src.rag.document_processor import DocumentProcessor
from src.remote_sensing.data_fetcher import RemoteSensingDataHub, NDVIAnalyzer
from src.crop_recommendation.recommender import CropRecommendationEngine
from src.multilingual.language_handler import MultilingualHandler
from src.llm.generator import LLMGenerator
from src.evaluation.evaluator import EvaluationFramework


# Page configuration
st.set_page_config(
    page_title="Punjab Farmer Advisory System | ਪੰਜਾਬ ਖੇਤੀ ਸਲਾਹ",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a5f2a 0%, #2d8a4e 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #2d8a4e;
        margin: 5px 0;
    }
    .stChatMessage {
        border-radius: 10px;
    }
    .source-tag {
        background: #e8f5e9;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8em;
        color: #1a5f2a;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_system():
    """Initialize all system components (cached)."""
    rag = RAGPipeline(
        knowledge_base_path="knowledge_base",
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size=512,
        chunk_overlap=50,
        top_k=5
    )
    rag.initialize(force_rebuild=False)
    
    remote_sensing = RemoteSensingDataHub()
    crop_recommender = CropRecommendationEngine()
    language_handler = MultilingualHandler()
    llm_generator = LLMGenerator(
        provider="openai",
        model="gpt-3.5-turbo",
        temperature=0.3,
        max_tokens=1024
    )
    
    return {
        "rag": rag,
        "remote_sensing": remote_sensing,
        "crop_recommender": crop_recommender,
        "language_handler": language_handler,
        "llm_generator": llm_generator
    }


def format_remote_sensing_data(data: dict, lang: str = "en") -> str:
    """Format remote sensing data for display."""
    if "error" in data:
        return f"⚠️ {data['error']}"
    
    lines = []
    lines.append("🛰️ **Real-Time Remote Sensing Data**\n")
    
    # NDVI
    ndvi = data.get("vegetation_index", {})
    if ndvi:
        ndvi_val = ndvi.get("ndvi_value", 0)
        health = ndvi.get("crop_health_status", "unknown")
        emoji = "🟢" if health == "healthy" else ("🟡" if health == "moderate" else "🔴")
        lines.append(f"{emoji} **NDVI:** {ndvi_val:.3f} ({health})")
    
    # Soil Moisture
    soil = data.get("soil_moisture", {})
    if soil:
        sm = soil.get("soil_moisture", 0)
        status = soil.get("status", "unknown")
        lines.append(f"💧 **Soil Moisture:** {sm*100:.1f}% ({status})")
    
    # Weather
    weather = data.get("weather", {})
    if weather:
        temp = weather.get("temperature", {})
        rain = weather.get("rainfall", {})
        if temp:
            lines.append(f"🌡️ **Temperature:** {temp.get('avg', 'N/A')}°C (Range: {temp.get('min', '?')}-{temp.get('max', '?')}°C)")
        if rain:
            lines.append(f"🌧️ **Rainfall:** {rain.get('total_mm', 'N/A')}mm")
    
    zone = data.get("agro_climatic_zone", "Unknown")
    lines.append(f"\n📍 **Agro-Climatic Zone:** {zone}")
    
    return "\n".join(lines)


def process_query(system: dict, query: str, language: str, district: str, 
                  soil_ph: float, water_available: str, season: str,
                  previous_crop: str) -> dict:
    """Process a farmer query through the full pipeline."""
    
    lang_handler = system["language_handler"]
    
    # 1. Detect language if auto
    if language == "auto":
        detected = lang_handler.detect_language(query)
        response_lang = detected.code
    else:
        response_lang = language
    
    # 2. Detect query intent
    intent = lang_handler.detect_query_intent(query, response_lang)
    
    # 3. Check if this is a crop recommendation query
    is_recommendation = intent in ["crop_selection", "diversification"]
    
    # 4. Get RAG context
    start_time = time.time()
    rag_result = system["rag"].query(query, k=5)
    context = rag_result["context"]
    sources = rag_result["sources"]
    
    # 5. Build system prompt
    system_prompt = lang_handler.get_system_prompt(response_lang, context)
    
    # 6. Generate response using LLM
    llm_response = system["llm_generator"].generate(
        query=query,
        context=context,
        system_prompt=system_prompt,
        sources=sources,
        language=response_lang
    )
    
    answer = llm_response.text
    
    # 7. Add crop recommendations if applicable
    if is_recommendation and district:
        zone = system["remote_sensing"]._get_agro_climatic_zone(
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(district, (30.9, 75.8))
        )
        
        recs = system["crop_recommender"].get_recommendations(
            district=district,
            zone=zone,
            soil_ph=soil_ph,
            water_available=water_available,
            season=season,
            previous_crop=previous_crop if previous_crop else None,
            language=response_lang,
            soil_moisture=0.25,
            temperature=25.0
        )
        
        rec_text = system["crop_recommender"].format_recommendations_text(recs, response_lang)
        answer += "\n\n---\n\n" + rec_text
    
    # 8. Format response with sources
    formatted = lang_handler.format_response(answer, sources, response_lang)
    
    response_time = (time.time() - start_time) * 1000
    
    return {
        "answer": formatted,
        "raw_answer": answer,
        "sources": sources,
        "context": context,
        "language": response_lang,
        "intent": intent,
        "response_time_ms": response_time,
        "rag_stats": system["rag"].get_pipeline_stats()
    }


# ========== SIDEBAR ==========
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/wheat.png", width=80)
    st.title("🌾 Punjab Farmer Advisory")
    st.caption("AI-Based Multilingual Advisory System")
    
    st.divider()
    
    # Language selection
    language_options = {
        "ਪੰਜਾਬੀ (Punjabi)": "pa",
        "हिन्दी (Hindi)": "hi",
        "English": "en",
        "🔄 Auto-detect": "auto"
    }
    selected_lang_name = st.selectbox(
        "🗣️ Select Language / ਭਾਸ਼ਾ ਚੁਣੋ",
        options=list(language_options.keys()),
        index=0
    )
    selected_language = language_options[selected_lang_name]
    
    st.divider()
    
    # Location settings
    st.subheader("📍 Location Settings")
    
    district_list = [
        "Ludhiana", "Jalandhar", "Amritsar", "Patiala", "Sangrur",
        "Bathinda", "Ferozepur", "Moga", "Hoshiarpur", "Gurdaspur",
        "Rupnagar", "Faridkot", "Muktsar", "Kapurthala", "Nawanshahr",
        "Tarn Taran", "Barnala", "Malerkotla", "Pathankot", "Fazilka"
    ]
    selected_district = st.selectbox("District", district_list, index=0)
    
    col1, col2 = st.columns(2)
    with col1:
        soil_ph = st.number_input("Soil pH", min_value=4.0, max_value=10.0, value=7.0, step=0.1)
    with col2:
        water_options = {"Low 💧": "low", "Moderate 💧💧": "moderate", "High 💧💧💧": "high"}
        selected_water = st.selectbox("Water Available", list(water_options.keys()), index=1)
        water_available = water_options[selected_water]
    
    season_options = {"🔄 Auto": "auto", "Kharif (Jun-Oct)": "kharif", 
                     "Rabi (Oct-Mar)": "rabi", "Zaid (Mar-Jun)": "zaid"}
    selected_season_name = st.selectbox("Season", list(season_options.keys()), index=0)
    season = season_options[selected_season_name]
    
    crop_options = ["None", "Rice", "Wheat", "Cotton", "Maize", "Mustard", 
                   "Chickpea", "Moong", "Soybean", "Barley"]
    previous_crop = st.selectbox("Previous Crop", crop_options, index=0)
    
    st.divider()
    
    # Remote Sensing Data
    st.subheader("🛰️ Remote Sensing Data")
    if st.button("📡 Fetch Real-Time Data", use_container_width=True):
        with st.spinner("Fetching satellite data..."):
            rs_data = system["remote_sensing"].get_location_profile(selected_district)
            st.session_state.rs_data = rs_data
    
    if "rs_data" in st.session_state:
        st.markdown(format_remote_sensing_data(st.session_state.rs_data, selected_language))
    
    st.divider()
    
    # Pipeline status
    st.subheader("⚙️ System Status")
    if "system" in st.session_state:
        stats = st.session_state.system["rag"].get_pipeline_stats()
        vs_stats = stats.get("vector_store", {})
        st.metric("Documents Indexed", vs_stats.get("index_size", "N/A"))
        st.metric("Status", "✅ Ready" if stats.get("initialized") else "❌ Not Ready")
    
    st.divider()
    st.caption("Built with LangChain + FAISS + Sentence Transformers")
    st.caption("Data: NASA POWER, MODIS NDVI, Sentinel-2")


# ========== MAIN CONTENT ==========
# Header
st.markdown("""
<div class="main-header">
    <h1>🌾 Punjab Farmer Advisory System</h1>
    <h3>ਪੰਜਾਬ ਖੇਤੀ ਸਲਾਹ ਪ੍ਰਣਾਲੀ | कृषि सलाह प्रणाली</h3>
    <p>AI-Based Multilingual Advisory for Crop Selection, Soil Health, Irrigation & Pest Management</p>
</div>
""", unsafe_allow_html=True)

# Initialize system
if "system" not in st.session_state:
    with st.spinner("Initializing AI system... (first run may take a few minutes)"):
        st.session_state.system = initialize_system()

system = st.session_state.system

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": """🙏 Welcome to the Punjab Farmer Advisory System!

I can help you with:
- 🌾 **Crop Selection & Diversification** - Which crop to grow
- 🌱 **Soil Health** - pH, nutrients, fertilizers
- 💧 **Irrigation** - Water management, schedules
- 🐛 **Pest & Disease** - Identification and control
- 🌦️ **Weather** - Climate-based farming advice
- 📊 **Remote Sensing** - NDVI, soil moisture data

Ask me anything in **Punjabi, Hindi, or English**!

**Example queries:**
- "Which crop can I grow after paddy with less water?"
- "ਮੇਰੀ ਕਣਕ ਦੇ ਪੱਤੇ ਪੀਲੇ ਹੋ ਰਹੇ ਹਨ, क्या करूं?"
- "How to control bollworm in cotton?"
"""
        }
    ]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "metadata" in message:
            meta = message["metadata"]
            cols = st.columns(3)
            with cols[0]:
                st.caption(f"⏱️ {meta.get('response_time', 0):.0f}ms")
            with cols[1]:
                st.caption(f"🎯 {meta.get('intent', 'general')}")
            with cols[2]:
                st.caption(f"🌐 {meta.get('language', 'en')}")

# Chat input
if query := st.chat_input("Ask your agricultural question... / ਆਪਣਾ ਖੇਤੀ ਸਵਾਲ ਪੁੱਛੋ..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    
    # Process query
    with st.chat_message("assistant"):
        with st.spinner("🤔 Analyzing your query and retrieving knowledge..."):
            response = process_query(
                system=system,
                query=query,
                language=selected_language,
                district=selected_district,
                soil_ph=soil_ph,
                water_available=water_available,
                season=season,
                previous_crop=previous_crop if previous_crop != "None" else ""
            )
        
        st.markdown(response["answer"])
        
        # Show metadata
        cols = st.columns(3)
        with cols[0]:
            st.caption(f"⏱️ {response['response_time_ms']:.0f}ms")
        with cols[1]:
            st.caption(f"🎯 Intent: {response['intent']}")
        with cols[2]:
            st.caption(f"🌐 Language: {response['language']}")
        
        # Show sources
        if response["sources"]:
            with st.expander("📚 Sources & References"):
                for i, src in enumerate(response["sources"], 1):
                    st.markdown(f"**{i}.** {src['source']} (Relevance: {src['relevance']:.0%})")
                    if src.get('excerpt'):
                        st.caption(src['excerpt'][:200])
    
    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response["answer"],
        "metadata": {
            "response_time": response["response_time_ms"],
            "intent": response["intent"],
            "language": response["language"],
            "num_sources": len(response["sources"])
        }
    })

# ========== QUICK ACTIONS ==========
st.divider()
st.subheader("🚀 Quick Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🌾 Crop Recommendations", use_container_width=True):
        zone = system["remote_sensing"]._get_agro_climatic_zone(
            *NDVIAnalyzer.PUNJAB_DISTRICTS.get(selected_district, (30.9, 75.8))
        )
        recs = system["crop_recommender"].get_recommendations(
            district=selected_district,
            zone=zone,
            soil_ph=soil_ph,
            water_available=water_available,
            season=season,
            language=selected_language
        )
        rec_text = system["crop_recommender"].format_recommendations_text(recs, selected_language)
        st.markdown(rec_text)

with col2:
    if st.button("🛰️ Fetch Satellite Data", use_container_width=True):
        with st.spinner("Fetching..."):
            rs_data = system["remote_sensing"].get_location_profile(selected_district)
            st.session_state.rs_data = rs_data
            st.markdown(format_remote_sensing_data(rs_data, selected_language))

with col3:
    if st.button("📊 Soil Health Report", use_container_width=True):
        soil_data = system["remote_sensing"].get_soil_health_summary(selected_district)
        st.json(soil_data)

# ========== FOOTER ==========
st.divider()
st.caption("""
**About:** This system uses RAG (Retrieval-Augmented Generation) with a curated agricultural knowledge base for Punjab's 5 agro-climatic zones. 
Remote sensing data is sourced from NASA POWER, MODIS NDVI, and Sentinel-2 satellite imagery. 
The system supports queries in Punjabi (ਪੰਜਾਬੀ), Hindi (हिन्दी), and English.

**Disclaimer:** This is an AI-generated advisory system. Always consult local agriculture officers (KVK, DAO) for field-level decisions.
""")
