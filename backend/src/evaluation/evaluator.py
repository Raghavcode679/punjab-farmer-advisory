"""
Evaluation Framework
Measures answer accuracy, hallucination, and system performance.
"""
import json
import time
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class EvaluationResult:
    """Single evaluation result."""
    query: str
    answer: str
    sources: List[Dict]
    language: str
    response_time_ms: float
    hallucination_score: float  # 0 = no hallucination, 1 = full hallucination
    relevance_score: float  # 0 = irrelevant, 1 = fully relevant
    completeness_score: float  # 0 = incomplete, 1 = complete
    language_accuracy: float  # 0 = wrong language, 1 = correct
    source_coverage: float  # 0 = no sources cited, 1 = all sources cited
    overall_score: float
    issues: List[str]
    timestamp: str


@dataclass
class BenchmarkQuery:
    """A benchmark query for evaluation."""
    query: str
    expected_keywords: List[str]
    expected_language: str
    category: str
    difficulty: str  # easy, medium, hard


class EvaluationFramework:
    """
    Comprehensive evaluation framework for the Farmer Advisory System.
    
    Metrics:
    1. Answer Relevance - Does the answer address the query?
    2. Hallucination Detection - Is the answer grounded in retrieved context?
    3. Completeness - Does the answer cover all aspects?
    4. Language Accuracy - Is the response in the correct language?
    5. Source Coverage - Are relevant sources cited?
    6. Response Time - System latency
    """
    
    # Benchmark queries covering all categories
    BENCHMARK_QUERIES = [
        # Crop Selection
        BenchmarkQuery(
            query="Which crop can I grow after paddy with less water?",
            expected_keywords=["maize", "wheat", "mustard", "chickpea", "moong", "water", "less"],
            expected_language="en",
            category="crop_selection",
            difficulty="easy"
        ),
        BenchmarkQuery(
            query="ਮੇਰੀ ਕਣਕ ਦੇ ਪੱਤੇ ਪੀਲੇ ਹੋ ਰਹੇ ਹਨ, ਕੀ ਕਰਾਂ?",
            expected_keywords=["ਪੀਲੇ ਪੱਤੇ", "ਨਾਈਟ੍ਰੋਜਨ", "ਜ਼ਿੰਕ", "ਖਾਦ"],
            expected_language="pa",
            category="pest_disease",
            difficulty="medium"
        ),
        BenchmarkQuery(
            query="मेरे गेहूं में पीले पत्ते आ रहे हैं, क्या करूं?",
            expected_keywords=["पीले पत्ते", "नाइट्रोजन", "जिंक", "खाद"],
            expected_language="hi",
            category="pest_disease",
            difficulty="medium"
        ),
        # Irrigation
        BenchmarkQuery(
            query="How many irrigations does wheat need?",
            expected_keywords=["4", "5", "6", "irrigation", "wheat", "crown root", "tillering", "flowering"],
            expected_language="en",
            category="irrigation",
            difficulty="easy"
        ),
        # Soil Health
        BenchmarkQuery(
            query="My soil pH is 8.5, what should I do?",
            expected_keywords=["gypsum", "alkaline", "pH", "reclamation", "pyrites"],
            expected_language="en",
            category="soil_health",
            difficulty="medium"
        ),
        # Diversification
        BenchmarkQuery(
            query="What are alternatives to rice-wheat system in Punjab?",
            expected_keywords=["maize", "cotton", "mustard", "diversification", "water", "alternative"],
            expected_language="en",
            category="diversification",
            difficulty="medium"
        ),
        # Pest Management
        BenchmarkQuery(
            query="How to control bollworm in cotton?",
            expected_keywords=["bollworm", "emamectin", "Bt", "pheromone", "trap"],
            expected_language="en",
            category="pest_disease",
            difficulty="easy"
        ),
        # Weather
        BenchmarkQuery(
            query="It hasn't rained for 20 days, my wheat is looking stressed. What should I do?",
            expected_keywords=["irrigation", "drought", "water", "stress", "wheat"],
            expected_language="en",
            category="weather",
            difficulty="medium"
        ),
    ]
    
    def __init__(self, results_dir: str = "data/processed/evaluation"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.results: List[EvaluationResult] = []
    
    def evaluate_response(
        self,
        query: str,
        answer: str,
        sources: List[Dict],
        context: str,
        language: str,
        response_time_ms: float,
        expected_keywords: Optional[List[str]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single response.
        
        Args:
            query: User query
            answer: Generated answer
            sources: Source references
            context: RAG context used
            language: Expected language
            response_time_ms: Response time in milliseconds
            expected_keywords: Expected keywords in answer
        
        Returns:
            EvaluationResult
        """
        issues = []
        
        # 1. Relevance Score
        relevance = self._calculate_relevance(query, answer, expected_keywords)
        
        # 2. Hallucination Score (lower is better)
        hallucination = self._detect_hallucination(answer, context)
        if hallucination > 0.5:
            issues.append(f"High hallucination risk ({hallucination:.2f})")
        
        # 3. Completeness Score
        completeness = self._calculate_completeness(query, answer, context)
        
        # 4. Language Accuracy
        lang_accuracy = self._check_language_accuracy(answer, language)
        if lang_accuracy < 0.8:
            issues.append(f"Language mismatch (expected {language})")
        
        # 5. Source Coverage
        source_cov = self._calculate_source_coverage(answer, sources, context)
        
        # 6. Overall Score (weighted average)
        overall = (
            relevance * 0.25 +
            (1 - hallucination) * 0.25 +
            completeness * 0.20 +
            lang_accuracy * 0.15 +
            source_cov * 0.15
        )
        
        # Performance issues
        if response_time_ms > 5000:
            issues.append(f"Slow response ({response_time_ms:.0f}ms)")
        
        result = EvaluationResult(
            query=query,
            answer=answer[:500],  # Truncate for storage
            sources=sources,
            language=language,
            response_time_ms=response_time_ms,
            hallucination_score=hallucination,
            relevance_score=relevance,
            completeness_score=completeness,
            language_accuracy=lang_accuracy,
            source_coverage=source_cov,
            overall_score=overall,
            issues=issues,
            timestamp=datetime.now().isoformat()
        )
        
        self.results.append(result)
        return result
    
    def _calculate_relevance(
        self, query: str, answer: str, expected_keywords: Optional[List[str]] = None
    ) -> float:
        """Calculate relevance of answer to query."""
        score = 0.0
        
        # Check keyword overlap between query and answer
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())
        
        if query_words:
            overlap = len(query_words & answer_words) / len(query_words)
            score += overlap * 0.4
        
        # Check expected keywords
        if expected_keywords:
            answer_lower = answer.lower()
            found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
            score += (found / len(expected_keywords)) * 0.6
        else:
            score += 0.5  # Default if no expected keywords
        
        return min(score, 1.0)
    
    def _detect_hallucination(self, answer: str, context: str) -> float:
        """
        Detect potential hallucinations by checking if answer claims
        are supported by the retrieved context.
        
        Returns 0.0 (no hallucination) to 1.0 (likely hallucination).
        """
        if not context or not answer:
            return 0.5
        
        # Split answer into sentences
        sentences = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]
        
        if not sentences:
            return 0.0
        
        unsupported_count = 0
        context_lower = context.lower()
        
        for sentence in sentences:
            # Check if key content words from sentence appear in context
            content_words = [
                w for w in sentence.lower().split()
                if len(w) > 3 and w not in {
                    'the', 'and', 'for', 'that', 'with', 'this', 'from',
                    'are', 'was', 'have', 'has', 'can', 'will', 'should',
                    'you', 'your', 'they', 'their', 'which', 'what', 'how'
                }
            ]
            
            if content_words:
                found_in_context = sum(1 for w in content_words if w in context_lower)
                support_ratio = found_in_context / len(content_words)
                
                if support_ratio < 0.3:  # Less than 30% of content words found in context
                    unsupported_count += 1
        
        return min(unsupported_count / max(len(sentences), 1), 1.0)
    
    def _calculate_completeness(self, query: str, answer: str, context: str) -> float:
        """Calculate how completely the answer addresses the query."""
        score = 0.0
        
        # Check if answer has substance
        if len(answer) > 200:
            score += 0.3
        elif len(answer) > 50:
            score += 0.15
        
        # Check for structured information
        if any(marker in answer for marker in ['**', '-', '1.', '2.', '•']):
            score += 0.2
        
        # Check for actionable advice keywords
        action_words = ['apply', 'use', 'add', 'install', 'practice', 'avoid',
                       'recommend', 'suggest', 'consider', 'should', 'can']
        answer_lower = answer.lower()
        action_count = sum(1 for w in action_words if w in answer_lower)
        score += min(action_count * 0.1, 0.3)
        
        # Check for numerical/quantitative info
        import re
        numbers = re.findall(r'\d+\.?\d*', answer)
        if numbers:
            score += 0.2
        
        return min(score, 1.0)
    
    def _check_language_accuracy(self, answer: str, expected_lang: str) -> float:
        """Check if the response is in the expected language."""
        if expected_lang == "en":
            # For English, check that most characters are Latin
            latin_count = sum(1 for c in answer if ord(c) < 128)
            return latin_count / max(len(answer), 1)
        elif expected_lang == "hi":
            # Check for Devanagari script
            devanagari_count = sum(1 for c in answer if 0x0900 <= ord(c) <= 0x097F)
            return min(devanagari_count / max(len(answer) * 0.2, 1), 1.0)
        elif expected_lang == "pa":
            # Check for Gurmukhi script
            gurmukhi_count = sum(1 for c in answer if 0x0A00 <= ord(c) <= 0x0A7F)
            return min(gurmukhi_count / max(len(answer) * 0.2, 1), 1.0)
        return 0.5
    
    def _calculate_source_coverage(self, answer: str, sources: List[Dict], context: str) -> float:
        """Calculate how well sources are utilized."""
        if not sources:
            return 0.0
        
        score = 0.0
        
        # Check if sources are cited in answer
        answer_lower = answer.lower()
        cited = 0
        for src in sources:
            source_name = src.get("source", "").lower()
            if source_name and source_name in answer_lower:
                cited += 1
        
        if sources:
            score += (cited / len(sources)) * 0.5
        
        # Bonus for having any sources
        if len(sources) >= 2:
            score += 0.3
        
        # Check for reference markers
        if any(marker in answer for marker in ['Reference', 'Source', 'According to']):
            score += 0.2
        
        return min(score, 1.0)
    
    def run_benchmark(self, system_query_fn) -> Dict:
        """
        Run full benchmark evaluation.
        
        Args:
            system_query_fn: Function that takes (query, language) and returns response dict
        
        Returns:
            Benchmark results summary
        """
        results = []
        
        for benchmark in self.BENCHMARK_QUERIES:
            start_time = time.time()
            
            try:
                response = system_query_fn(benchmark.query, benchmark.expected_language)
                answer = response.get("answer", "")
                sources = response.get("sources", [])
                context = response.get("context", "")
            except Exception as e:
                answer = f"Error: {str(e)}"
                sources = []
                context = ""
            
            response_time = (time.time() - start_time) * 1000
            
            eval_result = self.evaluate_response(
                query=benchmark.query,
                answer=answer,
                sources=sources,
                context=context,
                language=benchmark.expected_language,
                response_time_ms=response_time,
                expected_keywords=benchmark.expected_keywords
            )
            
            results.append({
                "benchmark": asdict(benchmark),
                "evaluation": asdict(eval_result)
            })
        
        # Calculate summary statistics
        summary = self._calculate_summary(results)
        
        # Save results
        self._save_results(results, summary)
        
        return summary
    
    def _calculate_summary(self, results: List[Dict]) -> Dict:
        """Calculate summary statistics from benchmark results."""
        if not results:
            return {"error": "No results"}
        
        evals = [r["evaluation"] for r in results]
        
        summary = {
            "total_queries": len(results),
            "avg_relevance": sum(e["relevance_score"] for e in evals) / len(evals),
            "avg_hallucination": sum(e["hallucination_score"] for e in evals) / len(evals),
            "avg_completeness": sum(e["completeness_score"] for e in evals) / len(evals),
            "avg_language_accuracy": sum(e["language_accuracy"] for e in evals) / len(evals),
            "avg_source_coverage": sum(e["source_coverage"] for e in evals) / len(evals),
            "avg_overall_score": sum(e["overall_score"] for e in evals) / len(evals),
            "avg_response_time_ms": sum(e["response_time_ms"] for e in evals) / len(evals),
            "total_issues": sum(len(e["issues"]) for e in evals),
            "category_breakdown": {},
            "difficulty_breakdown": {}
        }
        
        # Category breakdown
        for r in results:
            cat = r["benchmark"]["category"]
            if cat not in summary["category_breakdown"]:
                summary["category_breakdown"][cat] = []
            summary["category_breakdown"][cat].append(r["evaluation"]["overall_score"])
        
        for cat, scores in summary["category_breakdown"].items():
            summary["category_breakdown"][cat] = {
                "avg_score": sum(scores) / len(scores),
                "count": len(scores)
            }
        
        # Difficulty breakdown
        for r in results:
            diff = r["benchmark"]["difficulty"]
            if diff not in summary["difficulty_breakdown"]:
                summary["difficulty_breakdown"][diff] = []
            summary["difficulty_breakdown"][diff].append(r["evaluation"]["overall_score"])
        
        for diff, scores in summary["difficulty_breakdown"].items():
            summary["difficulty_breakdown"][diff] = {
                "avg_score": sum(scores) / len(scores),
                "count": len(scores)
            }
        
        return summary
    
    def _save_results(self, results: List[Dict], summary: Dict):
        """Save evaluation results to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results
        results_path = os.path.join(self.results_dir, f"benchmark_{timestamp}.json")
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save summary
        summary_path = os.path.join(self.results_dir, f"summary_{timestamp}.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {results_path}")
        print(f"Summary saved to {summary_path}")
    
    def print_report(self, summary: Dict):
        """Print a formatted evaluation report."""
        print("\n" + "=" * 60)
        print("  FARMER ADVISORY SYSTEM - EVALUATION REPORT")
        print("=" * 60)
        
        print(f"\nTotal Queries Evaluated: {summary['total_queries']}")
        print(f"\n--- Performance Metrics ---")
        print(f"  Relevance Score:      {summary['avg_relevance']:.2%}")
        print(f"  Hallucination Rate:   {summary['avg_hallucination']:.2%} (lower is better)")
        print(f"  Completeness Score:   {summary['avg_completeness']:.2%}")
        print(f"  Language Accuracy:    {summary['avg_language_accuracy']:.2%}")
        print(f"  Source Coverage:      {summary['avg_source_coverage']:.2%}")
        print(f"  Overall Score:        {summary['avg_overall_score']:.2%}")
        print(f"  Avg Response Time:    {summary['avg_response_time_ms']:.0f}ms")
        print(f"  Total Issues Found:   {summary['total_issues']}")
        
        print(f"\n--- Category Breakdown ---")
        for cat, data in summary.get("category_breakdown", {}).items():
            print(f"  {cat}: {data['avg_score']:.2%} ({data['count']} queries)")
        
        print(f"\n--- Difficulty Breakdown ---")
        for diff, data in summary.get("difficulty_breakdown", {}).items():
            print(f"  {diff}: {data['avg_score']:.2%} ({data['count']} queries)")
        
        print("\n" + "=" * 60)
