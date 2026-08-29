"""
Vector Store Module
Manages FAISS index for similarity search in the RAG pipeline.
"""
import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


@dataclass
class RetrievalResult:
    """Result from vector similarity search."""
    documents: List[Document]
    scores: List[float]
    query: str
    
    def to_context_string(self, max_docs: int = 5) -> str:
        """Convert retrieval results to context string for LLM."""
        context_parts = []
        for i, (doc, score) in enumerate(zip(self.documents[:max_docs], self.scores[:max_docs])):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(
                f"[Source: {source} | Relevance: {score:.2f}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(context_parts)


class VectorStoreManager:
    """Manage FAISS vector store for agricultural knowledge retrieval."""
    
    def __init__(
        self,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        persist_directory: str = "data/processed/faiss_index"
    ):
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        self.vector_store: Optional[FAISS] = None
    
    def create_index(self, documents: List[Document]) -> FAISS:
        """
        Create FAISS index from documents.
        
        Args:
            documents: List of LangChain Document objects
        
        Returns:
            FAISS vector store
        """
        if not documents:
            raise ValueError("No documents provided for indexing")
        
        print(f"Creating FAISS index with {len(documents)} documents...")
        
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Save index
        os.makedirs(self.persist_directory, exist_ok=True)
        self.vector_store.save_local(self.persist_directory)
        print(f"FAISS index saved to {self.persist_directory}")
        
        return self.vector_store
    
    def load_index(self) -> Optional[FAISS]:
        """Load existing FAISS index from disk."""
        if os.path.exists(self.persist_directory):
            try:
                self.vector_store = FAISS.load_local(
                    self.persist_directory,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f"Loaded FAISS index from {self.persist_directory}")
                return self.vector_store
            except Exception as e:
                print(f"Error loading index: {e}")
                return None
        return None
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add new documents to existing index."""
        if self.vector_store is None:
            self.vector_store = self.create_index(documents)
        else:
            self.vector_store.add_documents(documents)
            self.vector_store.save_local(self.persist_directory)
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.0
    ) -> RetrievalResult:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            score_threshold: Minimum similarity score
        
        Returns:
            RetrievalResult with matching documents
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create or load index first.")
        
        # Perform similarity search with scores
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        documents = []
        scores = []
        
        for doc, score in results:
            # Convert distance to similarity (FAISS returns L2 distance)
            similarity = 1.0 / (1.0 + score)
            if similarity >= score_threshold:
                documents.append(doc)
                scores.append(similarity)
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            query=query
        )
    
    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        keyword_boost: float = 0.3
    ) -> RetrievalResult:
        """
        Hybrid search combining semantic similarity with keyword matching.
        
        Args:
            query: Search query
            k: Number of results
            keyword_boost: Boost factor for keyword matches
        
        Returns:
            RetrievalResult
        """
        # Get semantic results
        semantic_results = self.similarity_search_with_score(query, k=k*2)
        
        # Apply keyword boost
        query_lower = query.lower()
        query_terms = set(query_lower.split())
        
        scored_results = []
        for doc, score in semantic_results:
            doc_text = doc.page_content.lower()
            keyword_matches = sum(1 for term in query_terms if term in doc_text)
            keyword_score = keyword_matches / len(query_terms) if query_terms else 0
            
            combined_score = score * (1 - keyword_boost) + keyword_score * keyword_boost
            scored_results.append((doc, combined_score))
        
        # Sort by combined score and take top k
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        documents = [doc for doc, _ in scored_results[:k]]
        scores = [score for _, score in scored_results[:k]]
        
        return RetrievalResult(
            documents=documents,
            scores=scores,
            query=query
        )
    
    def search_with_filters(
        self,
        query: str,
        category: Optional[str] = None,
        language: Optional[str] = None,
        k: int = 5
    ) -> RetrievalResult:
        """
        Search with metadata filters.
        
        Args:
            query: Search query
            category: Filter by document category
            language: Filter by language
            k: Number of results
        
        Returns:
            Filtered RetrievalResult
        """
        # Get more results than needed
        results = self.similarity_search(query, k=k*3)
        
        filtered_docs = []
        filtered_scores = []
        
        for doc, score in zip(results.documents, results.scores):
            # Apply filters
            if category and doc.metadata.get("category") != category:
                continue
            if language and doc.metadata.get("language") != language:
                continue
            
            filtered_docs.append(doc)
            filtered_scores.append(score)
            
            if len(filtered_docs) >= k:
                break
        
        return RetrievalResult(
            documents=filtered_docs,
            scores=filtered_scores,
            query=query
        )
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the vector store."""
        if self.vector_store is None:
            return {"status": "not_initialized"}
        
        return {
            "status": "active",
            "index_size": self.vector_store.index.ntotal,
            "embedding_model": self.embedding_model,
            "persist_directory": self.persist_directory
        }
    
    def rebuild_index(self, documents: List[Document]) -> FAISS:
        """Rebuild the entire FAISS index."""
        # Remove old index
        if os.path.exists(self.persist_directory):
            import shutil
            shutil.rmtree(self.persist_directory)
        
        return self.create_index(documents)
