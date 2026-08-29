# 🌾 AI-Based Multilingual Farmer Advisory System for Punjab

**An AI/ML-based crop diversification and farmer advisory framework using LLM and RAG**

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green)
![FAISS](https://img.shields.io/badge/FAISS-VectorDB-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-WebApp-red)

---

## 📋 Problem Statement

Develop an AI-based conversational farmer advisory system that provides reliable agricultural guidance in **Punjabi, Hindi, and English** for the five agro-climatic zones of Punjab. The system uses Large Language Models (LLM) with Retrieval-Augmented Generation (RAG) to answer farmer queries about crop selection, soil health, irrigation, pest management, and weather-based practices — backed by **real remote sensing data**.

## 🎯 Objectives

- ✅ Curated agricultural knowledge base for Punjab's 5 agro-climatic zones
- ✅ RAG-based question-answering with source references
- ✅ Multilingual support: Punjabi (ਪੰਜਾਬੀ), Hindi (हिन्दी), English
- ✅ Real-time remote sensing data (NDVI, soil moisture, weather)
- ✅ AI/ML crop diversification recommendations
- ✅ Interactive web-based conversational application
- ✅ Evaluation framework for accuracy and hallucination detection

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Farmer Advisory App                       │
│                    (Streamlit Web UI)                        │
├─────────────────────────────────────────────────────────────┤
│  Multilingual    │  Crop Rec Engine  │  Remote Sensing Hub  │
│  Handler         │  (Rule-based ML)  │  (NASA POWER/NDVI)   │
├─────────────────────────────────────────────────────────────┤
│              RAG Pipeline (LangChain)                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐     │
│  │ Document  │→│ Embeddings│→│ FAISS Vector Store    │     │
│  │ Processor │  │ (Sentence│  │ (Similarity Search)   │     │
│  │           │  │Transformers│ │                      │     │
│  └──────────┘  └──────────┘  └──────────────────────┘     │
├─────────────────────────────────────────────────────────────┤
│                    LLM Generator                             │
│              (OpenAI / Template Fallback)                    │
├─────────────────────────────────────────────────────────────┤
│              Knowledge Base + Evaluation                     │
│  ┌─────────────┐ ┌──────────┐ ┌────────────┐ ┌──────────┐ │
│  │ Agro-Climatic│ │ Crop     │ │ Pest       │ │ Soil &   │ │
│  │ Zone Docs    │ │ Guides   │ │ Management │ │ Irrigation│ │
│  └─────────────┘ └──────────┘ └────────────┘ └──────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 🌍 Punjab's 5 Agro-Climatic Zones

| Zone | Rainfall | Soil | Water | Key Crops |
|------|----------|------|-------|-----------|
| **Sub-Mountain (Shiwalik)** | 1000-1200mm | Sandy Loam | Moderate-High | Rice, Maize, Mango |
| **Central Plains** | 600-700mm | Alluvial Loam | Moderate | Rice, Wheat, Cotton |
| **Western Plains** | 350-450mm | Sandy | Low | Cotton, Mustard, Guar |
| **Trans-Ganga** | 600-700mm | Alluvial | Moderate | Rice, Wheat, Sugarcane |
| **Kandi (Foot Hills)** | 900-1100mm | Gravelly | Low | Maize, Fruits, Pulses |

---

## 🛰️ Remote Sensing Data Integration

### Real Data Sources
| Source | Data Type | Resolution | Update Frequency |
|--------|-----------|------------|------------------|
| **NASA POWER** | Weather (Temp, Rain, Solar) | Point data | Daily |
| **MODIS Terra** | NDVI (Vegetation Index) | 1km | 16-day |
| **Sentinel-2** | Multispectral imagery | 10m | 5-day |
| **SMAP** | Soil moisture | 9km | 2-3 day |

### Data Metrics
- **NDVI:** Crop health assessment (bare soil → dense vegetation)
- **Soil Moisture:** Volumetric water content for irrigation decisions
- **Temperature:** Min/Max for crop suitability analysis
- **Rainfall:** Cumulative and daily for water budgeting
- **Solar Radiation:** For evapotranspiration calculations

---

## 📁 Project Structure

```
punjab-farmer-advisory/
├── app/
│   └── streamlit_app.py          # Main Streamlit web application
├── knowledge_base/
│   ├── agro_climatic_zones/      # Zone-specific agricultural data
│   │   └── punjab_zones_overview.md
│   ├── crop_guides/              # Detailed crop management guides
│   │   └── punjab_crop_guide.md
│   ├── pest_disease/             # Pest & disease management
│   │   └── punjab_pest_management.md
│   ├── soil_management/          # Soil health guides
│   │   └── punjab_soil_health.md
│   └── irrigation/               # Irrigation management
│       └── punjab_irrigation_guide.md
├── src/
│   ├── rag/
│   │   ├── document_processor.py # Document chunking & processing
│   │   ├── vector_store.py       # FAISS vector database
│   │   └── rag_pipeline.py       # Full RAG orchestration
│   ├── remote_sensing/
│   │   └── data_fetcher.py       # NASA POWER, NDVI, Soil Moisture
│   ├── crop_recommendation/
│   │   └── recommender.py        # ML crop recommendation engine
│   ├── multilingual/
│   │   └── language_handler.py   # Punjabi/Hindi/English support
│   ├── llm/
│   │   └── generator.py          # LLM integration (OpenAI/fallback)
│   └── evaluation/
│       └── evaluator.py          # Accuracy & hallucination evaluation
├── config/
│   └── settings.yaml             # System configuration
├── data/
│   ├── raw/                      # Raw data storage
│   └── processed/                # Processed data & FAISS index
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <repository-url>
cd punjab-farmer-advisory
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 2. Configure (Optional - for OpenAI LLM)
```bash
# Create .env file
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

### 3. Run the Application
```bash
streamlit run app/streamlit_app.py
```

### 4. Access the Application
Open browser at `http://localhost:8501`

---

## 💬 Example Queries

### English
```
"Which crop can I grow after paddy with less water?"
"How to control bollworm in cotton?"
"My wheat leaves are turning yellow, what should I do?"
"What are alternatives to rice-wheat system?"
```

### Punjabi (ਪੰਜਾਬੀ)
```
"ਮੇਰੀ ਕਣਕ ਦੇ ਪੱਤੇ ਪੀਲੇ ਹੋ ਰਹੇ ਹਨ, ਕੀ ਕਰਾਂ?"
"ਝੋਨੇ ਤੋਂ ਬਾਅਦ ਘੱਟ ਪਾਣੀ ਵਾਲੀ ਕਿਹੜੀ ਫਸਲ ਬੋ ਸਕਦੇ ਹਾਂ?"
"ਮਿੱਟੀ ਦੀ ਸਿਹਤ ਕਿਵੇਂ ਸੁਧਾਰੀਏ?"
```

### Hindi (हिन्दी)
```
"मेरे गेहूं में पीले पत्ते आ रहे हैं, क्या करूं?"
"धान के बाद कम पानी वाली कौन सी फसल उगा सकते हैं?"
"कपास में बॉलवर्म कैसे नियंत्रित करें?"
```

---

## 🧪 Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **RAG Pipeline** | LangChain | Query processing & context retrieval |
| **Vector Database** | FAISS | Similarity search for knowledge retrieval |
| **Embeddings** | Sentence Transformers | Multilingual text embeddings |
| **LLM** | OpenAI GPT-3.5/Template | Response generation |
| **Remote Sensing** | NASA POWER API | Real-time weather data |
| **NDVI Analysis** | MODIS/Sentinel | Vegetation health monitoring |
| **Crop Recommendation** | Rule-based ML | AI crop diversification |
| **Multilingual NLP** | Custom + LangDetect | Punjabi/Hindi/English |
| **Web Application** | Streamlit | Interactive conversational UI |
| **Evaluation** | Custom framework | Accuracy & hallucination metrics |

---

## 📊 Evaluation Metrics

The system evaluates responses on 5 dimensions:

1. **Relevance Score** (25%) - Does the answer address the query?
2. **Hallucination Detection** (25%) - Is the answer grounded in retrieved context?
3. **Completeness** (20%) - Does the answer cover all aspects?
4. **Language Accuracy** (15%) - Is the response in the correct language?
5. **Source Coverage** (15%) - Are relevant sources cited?

### Running Benchmarks
```python
from src.evaluation.evaluator import EvaluationFramework

evaluator = EvaluationFramework()
summary = evaluator.run_benchmark(your_query_function)
evaluator.print_report(summary)
```

---

## 🌾 Crop Diversification Framework

### Water-Based Classification
| Category | Crops | Water (mm) |
|----------|-------|------------|
| **Low Water** | Chickpea, Mustard, Barley, Cumin, Moong | 300-500 |
| **Medium Water** | Wheat, Maize, Cotton, Soybean | 500-800 |
| **High Water** | Rice, Sugarcane | >800 |

### Recommended Rotations
| System | Benefit |
|--------|---------|
| **Maize-Wheat** | 40% less water than Rice-Wheat |
| **Cotton-Mustard** | Good for Western Punjab |
| **Moong-Wheat** | N-fixation, soil health |
| **Soybean-Wheat** | Protein-rich, improves soil |

---

## 📚 Knowledge Base Sources

- Punjab Agricultural University (PAU) crop guides
- Krishi Vigyan Kendra (KVK) advisories
- ICAR research publications
- Soil Health Card data (Government of India)
- NASA POWER meteorological data
- MODIS/Sentinel satellite imagery analysis
- PMKSY irrigation guidelines
- IPM (Integrated Pest Management) protocols

---

## 🔧 Configuration

Edit `config/settings.yaml` to customize:
- Agro-climatic zone parameters
- Crop database
- LLM provider settings
- RAG chunk size and retrieval parameters
- Remote sensing data sources
- Supported languages

---

## 📈 Future Enhancements

1. **Live Google Earth Engine integration** for real NDVI/time-series
2. **OCR-based crop disease detection** from farmer photos
3. **SMS/WhatsApp integration** for offline farmer access
4. **Market price integration** for income optimization
5. **Drone-based field monitoring** data ingestion
6. **Advanced ML models** (Random Forest, XGBoost) for crop recommendation
7. **Voice interface** in Punjabi/Hindi for illiterate farmers
8. **Mobile app** (React Native/Flutter) for field use

---

## 📄 License

This project is for educational/research purposes. Agricultural advice should always be verified with local agriculture officers.

---

## 🤝 Contributing

Contributions welcome! Areas of improvement:
- Additional knowledge base documents
- Better multilingual translations
- Remote sensing data pipeline
- Evaluation benchmark expansion
- UI/UX improvements

---

**Built with ❤️ for Punjab's Farmers**
