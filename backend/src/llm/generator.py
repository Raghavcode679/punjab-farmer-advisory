"""
LLM Generator v6 — Dynamic key loading
Keys are read from env at runtime, so /api/set-key works without restart.
"""
import os, json, base64, io, requests
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime

# Load .env from backend/ directory
from dotenv import load_dotenv
_backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
load_dotenv(os.path.join(_backend_dir, ".env"))


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: Dict
    sources: List[Dict]
    language: str


class ConversationalBrain:
    GREETINGS = {"en": {"hello","hi","hey","good morning","good afternoon","good evening","namaste","howdy"},
                 "hi": {"namaskar","namaste","hello","kaise hain"}, "pa": {"sat sri akal","hello","kive ho"}}
    IDENTITY = {"en": {"who are you","what are you","your name","about you","what can you do"},
                "hi": {"tum kaun ho","tumhara naam"}, "pa": {"tusi kaun ho","tuhada naam"}}
    THANKS = {"en": {"thank","thanks","appreciate","helpful"}, "hi": {"dhanyavaad","shukriya"}, "pa": {"dhanyavaad","shukriya"}}

    def classify(self, query, lang):
        q = query.lower().strip().rstrip("?!.")
        for lg in [lang, "en"]:
            if q in self.GREETINGS.get(lg, set()): return "greeting"
            for i in self.IDENTITY.get(lg, set()):
                if i in q: return "identity"
            for t in self.THANKS.get(lg, set()):
                if t in q: return "thanks"
        return "agricultural"


class GroqProvider:
    """Groq API — reads key dynamically from env."""
    API_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]

    def __init__(self):
        self._working_model = None

    @property
    def api_key(self):
        return os.getenv("GROQ_API_KEY", "")

    @property
    def working_model(self):
        return self._working_model

    def generate(self, messages, max_tokens=2048, temperature=0.3):
        if not self.api_key: return None
        models = [self._working_model] if self._working_model else self.MODELS
        for model in models:
            if not model: continue
            try:
                r = requests.post(self.API_URL,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
                    timeout=45)
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"]
                    if text and len(text) > 10:
                        self._working_model = model
                        return text.strip()
            except: continue
        return None


class GeminiProvider:
    """Google Gemini — reads key dynamically, supports VISION."""
    MODEL = "gemini-3.6-flash"

    def __init__(self):
        pass

    @property
    def api_key(self):
        return os.getenv("GEMINI_API_KEY", "")

    def generate(self, messages, max_tokens=2048, temperature=0.3):
        if not self.api_key: return None
        try:
            from google import genai
            client = genai.Client(api_key=self.api_key)
            prompt = "\n".join(
                f"{'System' if m['role']=='system' else 'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
                for m in messages)
            resp = client.models.generate_content(
                model=self.MODEL, contents=prompt,
                config=genai.types.GenerateContentConfig(max_output_tokens=max_tokens, temperature=temperature))
            return resp.text.strip() if resp.text else None
        except: return None

    def analyze_image(self, image_base64: str, prompt: str, max_tokens=2048):
        if not self.api_key: return None
        try:
            from google import genai
            from PIL import Image
            client = genai.Client(api_key=self.api_key)
            if "," in image_base64: image_base64 = image_base64.split(",", 1)[1]
            img_data = base64.b64decode(image_base64)
            img = Image.open(io.BytesIO(img_data))
            if img.width > 1024:
                ratio = 1024 / img.width
                img = img.resize((1024, int(img.height * ratio)))
            resp = client.models.generate_content(
                model=self.MODEL, contents=[prompt, img],
                config=genai.types.GenerateContentConfig(max_output_tokens=max_tokens, temperature=0.3))
            return resp.text.strip() if resp.text else None
        except Exception as e:
            print(f"Gemini vision error: {e}")
            return None


class HuggingFaceProvider:
    API_URL = "https://api-inference.huggingface.co/models/{model}"
    MODELS = ["mistralai/Mistral-7B-Instruct-v0.3"]

    @property
    def api_key(self):
        return os.getenv("HF_API_KEY", "")

    def generate(self, messages, max_tokens=2048, temperature=0.3):
        prompt = ""
        for m in messages:
            if m["role"] == "system": prompt += f"<|system|>\n{m['content']}\n"
            elif m["role"] == "user": prompt += f"<|user|>\n{m['content']}\n"
        prompt += "<|assistant|>\n"
        for model in self.MODELS:
            try:
                headers = {}
                if self.api_key: headers["Authorization"] = f"Bearer {self.api_key}"
                r = requests.post(self.API_URL.format(model=model), headers=headers,
                    json={"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "temperature": temperature}}, timeout=45)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, list) and data:
                        text = data[0].get("generated_text", "")
                        if text and len(text) > 20: return text.strip()
            except: continue
        return None


class LLMGenerator:
    AGRI_SYSTEM = """You are Dr. KisanAI — an expert agricultural advisor for Punjab, India.

FORMATTING RULES:
- When comparing crops/costs/profits, ALWAYS use Markdown tables:
| Column1 | Column2 | Column3 |
|---------|---------|----------|
| value1  | value2  | value3   |
- Use **bold headers** for sections
- Use numbered lists for steps, bullets for options
- Start with a 1-2 sentence summary
- End with a practical next-step action
- Be specific: crop names, quantities (kg/ha, ml/L), costs (₹)

KNOWLEDGE:
- 5 agro-climatic zones, 15+ crops, MSP prices, IPM protocols
- Soil health, irrigation, groundwater crisis
- Support English, Hindi, Punjabi
- When analyzing images: describe what you see, diagnose, prescribe treatments"""

    def __init__(self):
        self.groq = GroqProvider()
        self.gemini = GeminiProvider()
        self.hf = HuggingFaceProvider()
        self.brain = ConversationalBrain()
        self._last_model = "unknown"

    def generate(self, query, context, system_prompt, sources=None, language="en"):
        sources = sources or []
        intent = self.brain.classify(query, language)
        if intent == "greeting":
            return LLMResponse(text=self._greeting(language), model="conversational", usage={}, sources=sources, language=language)
        if intent == "identity":
            return LLMResponse(text=self._identity(language), model="conversational", usage={}, sources=sources, language=language)
        if intent == "thanks":
            return LLMResponse(text=self._thanks(language), model="conversational", usage={}, sources=sources, language=language)

        lang_hint = {"en": "Respond in English.", "hi": "Respond in Hindi.", "pa": "Respond in Punjabi."}.get(language, "English.")
        system = f"{self.AGRI_SYSTEM}\n\n{lang_hint}"
        if context: system += f"\n\nRELEVANT KNOWLEDGE:\n{context[:4000]}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]

        result = self._try_providers(messages)
        if result:
            return LLMResponse(text=result, model=self._last_model, usage={}, sources=sources, language=language)

        return LLMResponse(text="AI service temporarily unavailable. Please try again.\n\nKVK Helpline: 1800-180-1551",
            model="offline", usage={}, sources=sources, language=language)

    def analyze_image_with_vision(self, image_base64, district, language="en", question=""):
        lang_hint = {"en": "English", "hi": "Hindi", "pa": "Punjabi"}.get(language, "English")

        # If farmer asked a specific question, focus the analysis on that
        if question:
            prompt = f"""You are Dr. KisanAI, a crop disease and soil expert for Punjab, India.
A farmer from {district} district uploaded this image and asked: "{question}"
Respond in {lang_hint}. Focus your analysis on their specific question.
Use Markdown tables for any recommendations.

Provide:
1. **What You See** — Describe the crop, leaves, soil, visible issues
2. **Answer to Farmer's Question** — Directly address their question
3. **Diagnosis** — Disease, pest, nutrient deficiency, or soil problem
4. **Confidence** — High / Medium / Low
5. **Treatment Plan** (table):
| Product | Dosage | When to Apply | Cost/ha |
|---------|--------|---------------|---------|
6. **Prevention** — Steps to prevent recurrence
7. **Urgency** — Immediate / This week / Next season
Be specific, practical, use Indian product names."""
        else:
            prompt = f"""You are Dr. KisanAI, a crop disease and soil expert for Punjab, India.
A farmer from {district} district uploaded this image. Analyze it in detail.
Respond in {lang_hint}. Use Markdown tables for treatment plans.

Provide:
1. **What You See** — Describe the crop, leaves, soil, visible issues
2. **Diagnosis** — Disease, pest, nutrient deficiency, or soil problem
3. **Confidence** — High / Medium / Low
4. **Root Cause** — What caused this
5. **Treatment Plan** (table):
| Product | Dosage | When to Apply | Cost/ha |
|---------|--------|---------------|---------|
6. **Prevention** — Steps to prevent recurrence
7. **Urgency** — Immediate / This week / Next season
8. **Expert Advice** — When to visit KVK
Be specific, practical, use Indian product names."""

        # Try Gemini Vision
        if self.gemini.api_key and image_base64:
            result = self.gemini.analyze_image(image_base64, prompt)
            if result and len(result) > 100:
                self._last_model = "Gemini Vision"
                return LLMResponse(text=result, model="Gemini Vision", usage={}, sources=[], language=language)

        # Fallback: Groq text
        fallback = f"""A farmer from {district} uploaded a crop image. I cannot see it directly.
List the 5 most common crop issues in {district} this season with treatment tables.
Respond in {lang_hint}."""
        result = self.groq.generate([{"role": "system", "content": self.AGRI_SYSTEM}, {"role": "user", "content": fallback}])
        if result:
            model = f"Groq/{self.groq.working_model or 'AI'}"
            return LLMResponse(
                text=f"⚠️ **Image vision not available** — Gemini API key needed for photo analysis.\n\nGet free key: https://aistudio.google.com/apikey\nAdd to backend/.env: GEMINI_API_KEY=your_key\n\nHere are common issues in **{district}**:\n\n{result}",
                model=f"{model} (text-only)", usage={}, sources=[], language=language)

        return LLMResponse(text="AI unavailable. Check API keys in backend/.env", model="offline", usage={}, sources=[], language=language)

    def _try_providers(self, messages):
        for name, provider in [("Groq", self.groq), ("Gemini", self.gemini), ("HuggingFace", self.hf)]:
            try:
                result = provider.generate(messages)
                if result and len(result) > 20:
                    if name == "Groq" and provider.working_model:
                        self._last_model = f"Groq/{provider.working_model}"
                    else:
                        self._last_model = name
                    return result
            except: continue
        return None

    def _greeting(self, lang):
        h = datetime.now().hour
        g = "Good morning" if h < 12 else ("Good afternoon" if h < 17 else "Good evening")
        if lang == "pa": return f"🙏 ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਮੈਂ ਤੁਹਾਡਾ ਖੇਤੀ ਸਲਾਹਕਾਰ ਹਾਂ। ਫਸਲਾਂ, ਮਿੱਟੀ, ਸਿੰਚਾਈ, ਕੀੜਿਆਂ ਬਾਰੇ ਕੁਝ ਵੀ ਪੁੱਛੋ! 🌾"
        if lang == "hi": return f"🙏 नमस्ते! मैं आपका कृषि सलाहकार हूँ। फसलों, मिट्टी, सिंचाई, कीटों के बारे में कुछ भी पूछें! 🌾"
        return f"🙏 {g}! I'm Dr. KisanAI — your Punjab farming advisor.\n\n🌾 Crop selection & profit analysis\n🌱 Soil health & fertilizers\n💧 Irrigation & groundwater\n🐛 Pest & disease diagnosis\n📷 **Upload a photo** for instant AI diagnosis\n\nAsk me anything! 😊"

    def _identity(self, lang):
        if lang == "pa": return "🤖 ਮੈਂ **ਪੰਜਾਬ ਖੇਤੀ ਸਲਾਹ ਪ੍ਰਣਾਲੀ** ਹਾਂ। 15+ ਫਸਲਾਂ, 5 ਖੇਤੀ ਖੇਤਰ, ਰਿਮੋਟ ਸੈਂਸਿੰਗ ਡੇਟਾ। ਫੋਟੋ ਅੱਪਲੋਡ ਕਰਕੇ ਰੋਗ ਜਾਂਚ ਕਰੋ! 🌾"
        if lang == "hi": return "🤖 मैं **पंजाब कृषि सलाह प्रणाली** हूँ। 15+ फसलें, 5 कृषि क्षेत्र, रिमोट सेंसिंग। फोटो अपलोड करें! 🌾"
        return "🤖 I'm **Dr. KisanAI** — AI-powered agricultural advisor for Punjab.\n\n📷 Upload crop/soil photos for AI diagnosis\n📊 Visual charts comparing profit, water, groundwater\n🏪 Nearby market finder with prices\n🌾 15+ crops, 5 zones, real-time data\n\nAsk me anything!"

    def _thanks(self, lang):
        if lang == "pa": return "🙏 ਤੁਹਾਡਾ ਸਵਾਗਤ ਹੈ! ਹੋਰ ਸਵਾਲ ਪੁੱਛੋ। ਤੁਹਾਡੀ ਖੇਤੀ ਸਫਲ ਹੋਵੇ! 🌾"
        if lang == "hi": return "🙏 स्वागत है! और सवाल पूछें। खेती सफल हो! 🌾"
        return "🙏 You're welcome! Your farming success is my priority! 🌾"
