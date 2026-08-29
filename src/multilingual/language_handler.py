"""
Multilingual Language Handler
Supports Punjabi, Hindi, and English for farmer advisory.
"""
import re
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class LanguageInfo:
    """Information about a detected language."""
    code: str
    name: str
    native_name: str
    confidence: float


class MultilingualHandler:
    """Handle multilingual queries and responses."""
    
    # Language mappings
    LANGUAGES = {
        "en": {"name": "English", "native": "English", "code": "en"},
        "hi": {"name": "Hindi", "native": "हिन्दी", "code": "hi"},
        "pa": {"name": "Punjabi", "native": "ਪੰਜਾਬੀ", "code": "pa"}
    }
    
    # Script ranges for detection
    SCRIPT_RANGES = {
        "pa": (0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
        "hi": (0x0900, 0x097F),  # Devanagari (Hindi)
    }
    
    # Agricultural keywords for each language
    AGRI_KEYWORDS = {
        "en": [
            "crop", "soil", "water", "irrigation", "fertilizer", "pest",
            "disease", "wheat", "rice", "cotton", "maize", "harvest",
            "sow", "plant", "yield", "farm", "field", "rain", "drought",
            "manure", "seed", "leaf", "root", "stem", "flower", "fruit",
            "insect", "weed", "fungus", "bacteria", "spray", "apply",
            "grow", "cultivate", "nurture", "tend", "manage"
        ],
        "hi": [
            "फसल", "मिट्टी", "पानी", "सिंचाई", "खाद", "कीट",
            "रोग", "गेहूं", "चावल", "कपास", "मक्का", "कटाई",
            "बुवाई", "रोपण", "उपज", "खेत", "बारिश", "सूखा",
            "पत्ता", "जड़", "तना", "फूल", "फल", "कीटनाशक",
            "स्प्रे", "उपचार", "प्रबंधन", "विविधीकरण", "किसान"
        ],
        "pa": [
            "ਫਸਲ", "ਮਿੱਟੀ", "ਪਾਣੀ", "ਸਿੰਚਾਈ", "ਖਾਦ", "ਕੀੜਾ",
            "ਰੋਗ", "ਕਣਕ", "ਝੋਨਾ", "ਕਪਾਹ", "ਮੱਕੀ", "ਵਾਢੀ",
            "ਬਿਜਾਈ", "ਰੋਪਾਈ", "ਉਪਜ", "ਖੇਤ", "ਮੀਂਹ", "ਖ਼ੁਸ਼ਕੀ",
            "ਪੱਤਾ", "ਜੜ੍ਹ", "ਤਣਾ", "ਫੁੱਲ", "ਫਲ", "ਕੀਟਨਾਸ਼ਕ",
            "ਸਪ੍ਰੇ", "ਇਲਾਜ", "ਪ੍ਰਬੰਧ", "ਵੰਨ-ਸੁਵੰਨਾ", "ਕਿਸਾਨ"
        ]
    }
    
    # Common query patterns
    QUERY_PATTERNS = {
        "crop_selection": {
            "en": ["which crop", "what crop", "grow after", "sow after", "alternative crop"],
            "hi": ["कौन सी फसल", "क्या बोएं", "बाद में", "वैकल्पिक"],
            "pa": ["ਕਿਹੜੀ ਫਸਲ", "ਕੀ ਬੋਵਣਾ", "ਬਾਅਦ ਵਿੱਚ", "ਬਦਲ ਵਿੱਚ"]
        },
        "pest_disease": {
            "en": ["pest", "disease", "yellow leaves", "insect", "fungus", "spots"],
            "hi": ["कीट", "रोग", "पीले पत्ते", "कीड़ा", "फफूंद", "धब्बे"],
            "pa": ["ਕੀੜਾ", "ਰੋਗ", "ਪੀਲੇ ਪੱਤੇ", "ਕੀੜੇ", "ਫਫੂੰਦ", "ਨਿਸ਼ਾਨ"]
        },
        "irrigation": {
            "en": ["water", "irrigation", "pump", "drip", "sprinkler"],
            "hi": ["पानी", "सिंचाई", "पंप", "ड्रिप", "स्प्रिंकलर"],
            "pa": ["ਪਾਣੀ", "ਸਿੰਚਾਈ", "ਪੰਪ", "ਡ੍ਰਿਪ", "ਸਪ੍ਰਿੰਕਲਰ"]
        },
        "soil_health": {
            "en": ["soil", "pH", "organic", "nutrient", "fertilizer"],
            "hi": ["मिट्टी", "पीएच", "जैविक", "पोषक", "खाद"],
            "pa": ["ਮਿੱਟੀ", "ਪੀਐਚ", "ਜੈਵਿਕ", "ਪੋਸ਼ਕ", "ਖਾਦ"]
        },
        "weather": {
            "en": ["rain", "weather", "temperature", "drought", "flood"],
            "hi": ["बारिश", "मौसम", "तापमान", "सूखा", "बाढ़"],
            "pa": ["ਮੀਂਹ", "ਮੌਸਮ", "ਤਾਪਮਾਨ", "ਖ਼ੁਸ਼ਕੀ", "ਹੜ੍ਹ"]
        },
        "diversification": {
            "en": ["diversify", "alternative", "new crop", "switch", "replace"],
            "hi": ["विविधीकरण", "वैकल्पिक", "नई फसल", "बदलें", "प्रतिस्थापित"],
            "pa": ["ਵੰਨ-ਸੁਵੰਨਾ", "ਬਦਲ", "ਨਵੀਂ ਫਸਲ", "ਬਦਲੋ", "ਤਬਦੀਲ"]
        }
    }
    
    def detect_language(self, text: str) -> LanguageInfo:
        """
        Detect the language of input text.
        
        Uses a combination of script detection and keyword matching.
        """
        # First, check script
        script_lang = self._detect_by_script(text)
        if script_lang:
            confidence = self._calculate_keyword_confidence(text, script_lang)
            return LanguageInfo(
                code=script_lang,
                name=self.LANGUAGES[script_lang]["name"],
                native_name=self.LANGUAGES[script_lang]["native"],
                confidence=confidence
            )
        
        # For English text, check keyword density
        en_confidence = self._calculate_keyword_confidence(text, "en")
        
        return LanguageInfo(
            code="en",
            name="English",
            native_name="English",
            confidence=en_confidence
        )
    
    def _detect_by_script(self, text: str) -> Optional[str]:
        """Detect language by Unicode script."""
        for lang_code, (start, end) in self.SCRIPT_RANGES.items():
            char_count = sum(1 for c in text if start <= ord(c) <= end)
            if char_count > len(text) * 0.3:  # At least 30% of chars
                return lang_code
        return None
    
    def _calculate_keyword_confidence(self, text: str, lang_code: str) -> float:
        """Calculate confidence based on keyword matches."""
        text_lower = text.lower()
        keywords = self.AGRI_KEYWORDS.get(lang_code, [])
        
        matches = sum(1 for kw in keywords if kw.lower() in text_lower)
        confidence = min(matches / 3, 1.0)  # 3+ matches = full confidence
        
        return round(confidence, 2)
    
    def detect_query_intent(self, query: str, lang_code: str) -> str:
        """Detect the intent/topic of a query."""
        query_lower = query.lower()
        
        # Check each intent pattern
        best_match = "general"
        best_score = 0
        
        for intent, patterns in self.QUERY_PATTERNS.items():
            lang_patterns = patterns.get(lang_code, patterns.get("en", []))
            score = sum(1 for p in lang_patterns if p.lower() in query_lower)
            if score > best_score:
                best_score = score
                best_match = intent
        
        return best_match
    
    def get_response_language(self, query_lang: str, user_preference: Optional[str] = None) -> str:
        """
        Determine the language for the response.
        
        Priority: user preference > query language > default (Punjabi)
        """
        if user_preference and user_preference in self.LANGUAGES:
            return user_preference
        return query_lang
    
    def format_response(
        self,
        response: str,
        sources: list,
        target_lang: str,
        include_sources: bool = True
    ) -> str:
        """
        Format response with source references in the target language.
        
        Args:
            response: The generated response text
            sources: List of source references
            target_lang: Target language code
            include_sources: Whether to include source citations
        """
        header = {
            "en": "📋 **Agricultural Advisory**",
            "hi": "📋 **कृषि सलाह**",
            "pa": "📋 **ਖੇਤੀ ਸਲਾਹ**"
        }.get(target_lang, "📋 Agricultural Advisory")
        
        source_header = {
            "en": "📚 **References:**",
            "hi": "📚 **संदर्भ:**",
            "pa": "📚 **ਹਵਾਲੇ:**"
        }.get(target_lang, "📚 References:")
        
        disclaimer = {
            "en": "⚠️ This is AI-generated advice. Please consult local agriculture officers for field-level decisions.",
            "hi": "⚠️ यह AI-जनित सलाह है। कृषि अधिकारियों से परामर्श करें।",
            "pa": "⚠️ ਇਹ AI-ਜਨਿਤ ਸਲਾਹ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਸਥਾਨਕ ਖੇਤੀ ਅਧਿਕਾਰੀਆਂ ਨਾਲ ਸਲਾਹ ਕਰੋ।"
        }.get(target_lang, "")
        
        formatted = f"{header}\n\n{response}\n"
        
        if include_sources and sources:
            formatted += f"\n{source_header}\n"
            for i, src in enumerate(sources[:5], 1):
                source_name = src.get("source", "Unknown")
                relevance = src.get("relevance", 0)
                formatted += f"{i}. {source_name} (Relevance: {relevance:.0%})\n"
        
        formatted += f"\n{disclaimer}"
        
        return formatted
    
    def get_system_prompt(self, lang_code: str, context: str) -> str:
        """
        Generate system prompt for the LLM based on language.
        
        Args:
            lang_code: Target language code
            context: RAG context
        
        Returns:
            System prompt string
        """
        prompts = {
            "en": f"""You are an expert agricultural advisor for Punjab, India. 
You provide evidence-based advice to farmers about:
- Crop selection and diversification
- Soil health management
- Irrigation practices
- Pest and disease management
- Weather-based farming decisions
- Fertilizer recommendations

You must respond in English. Use the following agricultural knowledge base context to answer:

{context}

Always provide practical, actionable advice. Include specific crop names, quantities, and timing. 
If you don't have enough information, say so honestly.
Never give harmful advice that could damage crops or the environment.""",
            
            "hi": f"""आप पंजाब, भारत के लिए एक विशेष कृषि सलाहकार हैं।
आप किसानों को निम्नलिखित विषयों पर साक्ष्य-आधारित सलाह प्रदान करते हैं:
- फसल चयन और विविधीकरण
- मृदा स्वास्थ्य प्रबंधन
- सिंचाई प्रथाएँ
- कीट और रोग प्रबंधन
- मौसम-आधारित कृषि निर्णय
- खाद सिफारिशें

आपको हिंदी में उत्तर देना होगा। निम्नलिखित कृषि ज्ञान आधार के संदर्भ का उपयोग करें:

{context}

हमेशा व्यावहारिक, क्रियान्वयन योग्य सलाह दें। विशिष्ट फसलों के नाम, मात्रा और समय शामिल करें।
यदि आपके पास पर्याप्त जानकारी नहीं है, तो ईमानदारी से कहें।""",
            
            "pa": f"""ਤੁਸੀਂ ਪੰਜਾਬ, ਭਾਰਤ ਲਈ ਇੱਕ ਮਾਹਰ ਖੇਤੀ ਸਲਾਹਕਾਰ ਹੋ।
ਤੁਸੀਂ ਕਿਸਾਨਾਂ ਨੂੰ ਹੇਠ ਲਿਖੇ ਵਿਸ਼ਿਆਂ ਬਾਰੇ ਸਬੂਤ-ਅਧਾਰਿਤ ਸਲਾਹ ਦਿੰਦੇ ਹੋ:
- ਫਸਲ ਚੋਣ ਅਤੇ ਵੰਨ-ਸੁਵੰਣਾ
- ਮਿੱਟੀ ਸਿਹਤ ਪ੍ਰਬੰਧ
- ਸਿੰਚਾਈ ਅਭਿਆਸ
- ਕੀੜੇ ਅਤੇ ਰੋਗ ਪ੍ਰਬੰਧ
- ਮੌਸਮ-ਅਧਾਰਿਤ ਖੇਤੀ ਫ਼ੈਸਲੇ
- ਖਾਦ ਸਿਫ਼ਾਰਸ਼ਾਂ

ਤੁਹਾਨੂੰ ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦੇਣਾ ਹੋਵੇਗਾ। ਹੇਠ ਲਿਖੇ ਖੇਤੀ ਜਾਣਕਾਰੀ ਬੇਸ ਦੇ ਸੰਦਰਭ ਦੀ ਵਰਤੋਂ ਕਰੋ:

{context}

ਹਮੇਸ਼ਾ ਵਿਹਾਰਕ, ਕਾਰਵਾਈ ਯੋਗ ਸਲਾਹ ਦਿਓ। ਖਾਸ ਫਸਲਾਂ ਦੇ ਨਾਮ, ਮਾਤਰਾ ਅਤੇ ਸਮਾਂ ਸ਼ਾਮਲ ਕਰੋ।
ਜੇ ਤੁਹਾਡੇ ਕੋਲ ਲੋੜੀਂਦੀ ਜਾਣਕਾਰੀ ਨਹੀਂ ਹੈ, ਤਾਂ ਇਮਾਨਦਾਰੀ ਨਾਲ ਕਹੋ।"""
        }
        
        return prompts.get(lang_code, prompts["en"])
    
    def translate_query_for_retrieval(self, query: str, source_lang: str) -> str:
        """
        Translate query to English for better retrieval if needed.
        
        In production, use a proper translation API.
        For now, returns the original query with some normalization.
        """
        # For English queries, return as-is
        if source_lang == "en":
            return query
        
        # Simple transliteration for common terms
        transliterations = {
            "pa": {
                "ਕਣਕ": "wheat", "ਝੋਨਾ": "rice", "ਕਪਾਹ": "cotton",
                "ਮੱਕੀ": "maize", "ਸਰ੍ਹੋਂ": "mustard", "ਛੋਲੇ": "chickpea",
                "ਪੀਲੇ ਪੱਤੇ": "yellow leaves", "ਸਿੰਚਾਈ": "irrigation",
                "ਖਾਦ": "fertilizer", "ਕੀੜਾ": "pest", "ਰੋਗ": "disease",
                "ਮਿੱਟੀ": "soil", "ਪਾਣੀ": "water", "ਖੇਤ": "field/farm"
            },
            "hi": {
                "गेहूं": "wheat", "चावल": "rice", "कपास": "cotton",
                "मक्का": "maize", "सरसों": "mustard", "चना": "chickpea",
                "पीले पत्ते": "yellow leaves", "सिंचाई": "irrigation",
                "खाद": "fertilizer", "कीट": "pest", "रोग": "disease",
                "मिट्टी": "soil", "पानी": "water", "खेत": "field/farm"
            }
        }
        
        lang_dict = transliterations.get(source_lang, {})
        translated = query
        
        for native, english in lang_dict.items():
            translated = translated.replace(native, english)
        
        return translated
