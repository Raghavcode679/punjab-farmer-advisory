"""
RAG Pipeline Module
Orchestrates the full Retrieval-Augmented Generation pipeline.
"""
import os
import yaml
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.rag.document_processor import DocumentProcessor
from src.rag.vector_store import VectorStoreManager, RetrievalResult


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""
    answer: str
    sources: List[Dict]
    query: str
    language: str
    confidence: float
    retrieval_results: Optional[RetrievalResult] = None


class RAGPipeline:
    """
    Full RAG pipeline for agricultural advisory system.
    
    Flow: Query → Language Detection → Retrieval → Context Building → LLM Generation
    """
    
    def __init__(
        self,
        knowledge_base_path: str = "knowledge_base",
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        top_k: int = 5
    ):
        self.kb_path = knowledge_base_path
        self.top_k = top_k
        
        # Initialize document processor
        self.processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Initialize vector store
        self.vector_store = VectorStoreManager(
            embedding_model=embedding_model,
            persist_directory="data/processed/faiss_index"
        )
        
        self._initialized = False
    
    def initialize(self, force_rebuild: bool = False) -> bool:
        """
        Initialize the RAG pipeline.
        
        Args:
            force_rebuild: If True, rebuild index from scratch
        
        Returns:
            True if initialization successful
        """
        if force_rebuild:
            return self._build_index()
        
        # Try to load existing index
        existing_index = self.vector_store.load_index()
        if existing_index is not None:
            self._initialized = True
            print("RAG pipeline initialized with existing index")
            return True
        
        # Build new index
        return self._build_index()
    
    def _build_index(self) -> bool:
        """Build FAISS index from knowledge base documents."""
        print("Processing knowledge base documents...")
        
        # Process documents
        documents = self.processor.process_knowledge_base(self.kb_path)
        
        if not documents:
            print("No documents found in knowledge base!")
            return False
        
        # Get stats
        stats = self.processor.get_document_stats(documents)
        print(f"Processed {stats['total_documents']} document chunks")
        print(f"Categories: {stats['categories']}")
        
        # Create FAISS index
        self.vector_store.create_index(documents)
        
        self._initialized = True
        print("RAG pipeline initialized successfully")
        return True
    
    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        category: Optional[str] = None
    ) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            k: Number of results
            category: Filter by category
        
        Returns:
            RetrievalResult
        """
        if not self._initialized:
            raise RuntimeError("RAG pipeline not initialized. Call initialize() first.")
        
        k = k or self.top_k
        
        if category:
            return self.vector_store.search_with_filters(
                query=query,
                category=category,
                k=k
            )
        
        return self.vector_store.similarity_search(query=query, k=k)
    
    def build_context(
        self,
        query: str,
        k: Optional[int] = None,
        max_context_length: int = 3000
    ) -> str:
        """
        Build context string from retrieved documents.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            max_context_length: Maximum context length in characters
        
        Returns:
            Context string for LLM
        """
        results = self.retrieve(query, k=k)
        
        context_parts = []
        current_length = 0
        
        for doc, score in zip(results.documents, results.scores):
            source = doc.metadata.get("source", "Unknown")
            content = doc.page_content
            
            part = f"[Reference: {source} | Relevance: {score:.1%}]\n{content}"
            
            if current_length + len(part) > max_context_length:
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return "\n\n---\n\n".join(context_parts)
    
    def get_sources(
        self,
        query: str,
        k: Optional[int] = None
    ) -> List[Dict]:
        """
        Get source references for a query.
        
        Args:
            query: User query
            k: Number of results
        
        Returns:
            List of source dictionaries
        """
        results = self.retrieve(query, k=k)
        
        sources = []
        seen_sources = set()
        
        for doc, score in zip(results.documents, results.scores):
            source = doc.metadata.get("source", "Unknown")
            
            if source not in seen_sources:
                sources.append({
                    "source": source,
                    "relevance": round(score, 3),
                    "excerpt": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "category": doc.metadata.get("category", "general"),
                    "headers": doc.metadata.get("headers", [])
                })
                seen_sources.add(source)
        
        return sources
    
    def query(
        self,
        query: str,
        k: Optional[int] = None
    ) -> Dict:
        """
        Full RAG query - retrieve and prepare for LLM generation.
        
        Args:
            query: User query
            k: Number of documents to retrieve
        
        Returns:
            Dictionary with context, sources, and retrieval info
        """
        context = self.build_context(query, k=k)
        sources = self.get_sources(query, k=k)
        
        return {
            "query": query,
            "context": context,
            "sources": sources,
            "num_sources": len(sources),
            "pipeline_status": "ready_for_llm"
        }
    
    def get_pipeline_stats(self) -> Dict:
        """Get RAG pipeline statistics."""
        return {
            "initialized": self._initialized,
            "vector_store": self.vector_store.get_index_stats(),
            "knowledge_base_path": self.kb_path,
            "top_k": self.top_k
        }
