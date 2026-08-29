"""
Document Processing Module
Handles loading, chunking, and preparing agricultural documents for embedding.
"""
import os
import re
from typing import List, Dict
from dataclasses import dataclass
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


@dataclass
class ProcessedChunk:
    """A processed document chunk with metadata."""
    content: str
    source: str
    chunk_id: str
    metadata: Dict
    
    def to_langchain_document(self) -> Document:
        return Document(
            page_content=self.content,
            metadata={
                "source": self.source,
                "chunk_id": self.chunk_id,
                **self.metadata
            }
        )


class DocumentProcessor:
    """Process agricultural documents into chunks for RAG."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def process_knowledge_base(self, kb_path: str) -> List[Document]:
        """
        Process all documents in the knowledge base directory.
        
        Args:
            kb_path: Path to the knowledge_base directory
        
        Returns:
            List of LangChain Document objects
        """
        all_documents = []
        
        for root, dirs, files in os.walk(kb_path):
            for file in files:
                if file.endswith(('.md', '.txt', '.csv')):
                    file_path = os.path.join(root, file)
                    docs = self._process_file(file_path, kb_path)
                    all_documents.extend(docs)
        
        return all_documents
    
    def _process_file(self, file_path: str, kb_path: str) -> List[Document]:
        """Process a single file into chunks."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return []
        
        # Extract relative path for metadata
        rel_path = os.path.relpath(file_path, kb_path)
        category = rel_path.split(os.sep)[0] if os.sep in rel_path else "general"
        
        # Clean content
        content = self._clean_content(content)
        
        # Split into chunks
        chunks = self.text_splitter.split_text(content)
        
        documents = []
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 20:  # Skip very short chunks
                continue
            
            chunk_id = hashlib.md5(f"{rel_path}_{i}_{chunk[:50]}".encode()).hexdigest()[:12]
            
            # Extract section headers from chunk
            headers = self._extract_headers(chunk)
            
            metadata = {
                "file_path": file_path,
                "category": category,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "headers": headers,
                "language": self._detect_language(chunk)
            }
            
            processed_chunk = ProcessedChunk(
                content=chunk,
                source=rel_path,
                chunk_id=chunk_id,
                metadata=metadata
            )
            
            documents.append(processed_chunk.to_langchain_document())
        
        return documents
    
    def _clean_content(self, content: str) -> str:
        """Clean document content."""
        # Remove excessive whitespace
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r' {2,}', ' ', content)
        # Remove markdown formatting but keep structure
        content = re.sub(r'#{1,6}\s', '', content)
        content = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', content)
        # Remove table formatting
        content = re.sub(r'\|[-:]+\|', '', content)
        content = re.sub(r'\|([^|]+)\|', lambda m: ' - '.join(
            [x.strip() for x in m.group(1).split('|') if x.strip()]
        ), content)
        return content.strip()
    
    def _extract_headers(self, text: str) -> List[str]:
        """Extract section headers from text."""
        headers = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('#') or (len(line) < 100 and line.isupper()):
                headers.append(line.lstrip('#').strip())
        return headers[:3]  # Return top 3 headers
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection."""
        # Check for Gurmukhi (Punjabi)
        if re.search(r'[\u0A00-\u0A7F]', text):
            return "pa"
        # Check for Devanagari (Hindi)
        if re.search(r'[\u0900-\u097F]', text):
            return "hi"
        return "en"
    
    def get_document_stats(self, documents: List[Document]) -> Dict:
        """Get statistics about processed documents."""
        categories = {}
        languages = {"en": 0, "hi": 0, "pa": 0}
        total_chars = 0
        
        for doc in documents:
            cat = doc.metadata.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1
            lang = doc.metadata.get("language", "en")
            languages[lang] = languages.get(lang, 0) + 1
            total_chars += len(doc.page_content)
        
        return {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "categories": categories,
            "languages": languages,
            "avg_chunk_size": total_chars // len(documents) if documents else 0
        }
