"""
Explainable RAG Engine (Retrieval-Augmented Generation)
Designed for Technical Interviews & Demonstrations.

Core Pipeline Steps:
1. Document Ingestion & Chunking (Fixed-size with overlap)
2. Vector Embedding (Dense vector representation)
3. In-Memory Vector Store & Cosine Similarity Search
4. Top-K Context Retrieval
5. Context-Augmented Generation (Prompt Engineering + LLM call)
"""

import math
import re
from typing import List, Dict, Any, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None



class DocumentChunker:
    """
    Step 1: Document Chunking
    Splits long raw text into smaller overlapping chunks.
    Overlapping ensures boundary context isn't lost between chunks.
    """
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        self.chunk_size = chunk_size        # Number of characters per chunk
        self.chunk_overlap = chunk_overlap  # Character overlap between adjacent chunks

    def split_text(self, text: str, source_name: str = "doc") -> List[Dict[str, Any]]:
        chunks = []
        text = text.strip()
        if not text:
            return chunks

        start = 0
        chunk_id = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            # Try not to cut off words mid-sentence if possible
            if end < len(text):
                last_space = chunk_text.rfind(' ')
                if last_space > self.chunk_size // 2:
                    end = start + last_space
                    chunk_text = text[start:end]

            chunks.append({
                "chunk_id": f"{source_name}_chunk_{chunk_id}",
                "text": chunk_text.strip(),
                "source": source_name,
                "start_char": start,
                "end_char": end
            })

            chunk_id += 1
            start = end - self.chunk_overlap
            if start < 0 or start >= len(text) - self.chunk_overlap:
                break

        return chunks


class SimpleVectorEmbedder:
    """
    Step 2: Vector Embedding Generation
    Converts text chunks into dense numeric vectors.
    Uses an explainable TF-IDF / N-gram feature hashing approach in pure NumPy,
    ensuring 100% offline functionality without external heavy ML model downloads.
    """
    def __init__(self, vector_dim: int = 128):
        self.vector_dim = vector_dim

    def _tokenize(self, text: str) -> List[str]:
        # Lowercase and extract alphanumeric words
        return re.findall(r'\b\w+\b', text.lower())

    def embed_text(self, text: str) -> List[float]:
        """
        Maps tokens to fixed-size vector space using feature hashing + L2 normalization.
        """
        words = self._tokenize(text)
        
        if HAS_NUMPY:
            vector = np.zeros(self.vector_dim, dtype=np.float32)
            if not words:
                return vector
            for word in words:
                hash_val = hash(word)
                idx = abs(hash_val) % self.vector_dim
                sign = 1 if (hash_val > 0) else -1
                vector[idx] += sign
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            return vector
        else:
            vector = [0.0] * self.vector_dim
            if not words:
                return vector
            for word in words:
                hash_val = hash(word)
                idx = abs(hash_val) % self.vector_dim
                sign = 1.0 if (hash_val > 0) else -1.0
                vector[idx] += sign
            norm = math.sqrt(sum(x * x for x in vector))
            if norm > 0:
                vector = [x / norm for x in vector]
            return vector


class InMemoryVectorStore:
    """
    Step 3: Vector Database & Similarity Indexing
    Stores chunk metadata along with corresponding vector embeddings.
    Performs Cosine Similarity search over stored vectors.
    """
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.vectors: List[Any] = []

    def add_chunks(self, chunks: List[Dict[str, Any]], vectors: List[Any]):
        for chunk, vector in zip(chunks, vectors):
            self.chunks.append(chunk)
            self.vectors.append(vector)

    def clear(self):
        self.chunks.clear()
        self.vectors.clear()

    @staticmethod
    def cosine_similarity(v1: Any, v2: Any) -> float:
        """
        Formula: Cosine Similarity = (A . B) / (||A|| * ||B||)
        Measures the cosine of the angle between two vectors (1.0 = identical direction).
        """
        if HAS_NUMPY and isinstance(v1, np.ndarray):
            dot_product = np.dot(v1, v2)
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            if norm_v1 == 0 or norm_v2 == 0:
                return 0.0
            return float(dot_product / (norm_v1 * norm_v2))
        else:
            dot_product = sum(a * b for a, b in zip(v1, v2))
            norm_v1 = math.sqrt(sum(a * a for a in v1))
            norm_v2 = math.sqrt(sum(b * b for b in v2))
            if norm_v1 == 0 or norm_v2 == 0:
                return 0.0
            return dot_product / (norm_v1 * norm_v2)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Step 4: Top-K Vector Retrieval
        Calculates similarity scores for all stored vectors against the query vector.
        """
        if not self.vectors:
            return []

        results = []
        for idx, (chunk, vector) in enumerate(zip(self.chunks, self.vectors)):
            score = self.cosine_similarity(query_vector, vector)
            results.append({
                "score": round(score, 4),
                "similarity_percentage": f"{round(score * 100, 1)}%",
                "chunk": chunk
            })

        # Sort descending by similarity score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]


class ExplainableRAGPipeline:
    """
    Step 5: Full RAG Pipeline Coordinator
    Orchestrates Ingestion, Indexing, Retrieval, and Generation.
    """
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50, vector_dim: int = 128):
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = SimpleVectorEmbedder(vector_dim=vector_dim)
        self.vector_store = InMemoryVectorStore()
        self.documents: Dict[str, str] = {}

    def ingest_document(self, doc_name: str, content: str) -> Dict[str, Any]:
        """Reads document, chunks text, creates embeddings, and stores in index."""
        self.documents[doc_name] = content
        chunks = self.chunker.split_text(content, source_name=doc_name)

        vectors = [self.embedder.embed_text(chunk["text"]) for chunk in chunks]
        self.vector_store.add_chunks(chunks, vectors)

        return {
            "document_name": doc_name,
            "total_characters": len(content),
            "chunks_created": len(chunks)
        }

    def reset_store(self):
        self.vector_store.clear()
        self.documents.clear()

    def construct_augmented_prompt(self, query: str, retrieved_results: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved facts into a structured system prompt for the LLM.
        """
        context_blocks = []
        for idx, res in enumerate(retrieved_results, 1):
            chunk = res["chunk"]
            score_pct = res["similarity_percentage"]
            context_blocks.append(
                f"[Source {idx} - {chunk['source']} (Relevance: {score_pct})]\n{chunk['text']}"
            )

        context_str = "\n\n".join(context_blocks) if context_blocks else "No relevant context found."

        prompt = (
            "SYSTEM: You are a factual assistant. Answer the user question strictly using the provided context.\n"
            "If the answer cannot be determined from the context, state 'I cannot answer this based on the provided documents.'\n\n"
            f"=== RETRIEVED CONTEXT ===\n{context_str}\n=========================\n\n"
            f"USER QUESTION: {query}\n"
            "ANSWER:"
        )
        return prompt

    def query(self, user_question: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Executes full RAG query:
        1. Embed user question
        2. Similarity search over vector database
        3. Build context-augmented prompt
        4. Generate answer (Mock/Extractive mode for instant offline explanation)
        """
        query_vector = self.embedder.embed_text(user_question)
        retrieved_results = self.vector_store.search(query_vector, top_k=top_k)

        augmented_prompt = self.construct_augmented_prompt(user_question, retrieved_results)

        # Mock / Extractive Generation Logic (offline fallback)
        generated_answer = self._generate_answer_from_context(user_question, retrieved_results)

        return {
            "question": user_question,
            "retrieved_chunks": retrieved_results,
            "augmented_prompt": augmented_prompt,
            "generated_answer": generated_answer
        }

    def _generate_answer_from_context(self, question: str, retrieved_results: List[Dict[str, Any]]) -> str:
        """
        Extractive answer synthesizer for demonstration without needing paid API keys.
        """
        if not retrieved_results or retrieved_results[0]["score"] < 0.05:
            return "I cannot answer this based on the provided documents because no relevant context was found."

        best_chunk = retrieved_results[0]["chunk"]["text"]
        source_info = retrieved_results[0]["chunk"]["source"]

        # Simple factual summary of top matches
        matched_sentences = []
        q_words = set(re.findall(r'\b\w+\b', question.lower())) - {"what", "is", "the", "a", "an", "how", "much", "many", "for"}

        for sentence in re.split(r'(?<=[.!?])\s+', best_chunk):
            s_words = set(re.findall(r'\b\w+\b', sentence.lower()))
            if q_words & s_words:
                matched_sentences.append(sentence.strip())

        if matched_sentences:
            extracted_text = " ".join(matched_sentences[:2])
            return f"{extracted_text} (Source: {source_info})"
        else:
            return f"{best_chunk[:250]}... (Source: {source_info})"


if __name__ == "__main__":
    print("--- Running Test of Explainable RAG Engine ---")
    rag = ExplainableRAGPipeline(chunk_size=200, chunk_overlap=30)
    
    sample_text = (
        "Every full-time software engineer receives a home-office budget of $1,500. "
        "High-speed internet expenses are reimbursed up to $80 per month upon submitting receipt proof in Expensify. "
        "The company provides $2,000 annually per employee for professional development, including technical certifications."
    )
    
    rag.ingest_document("company_policy", sample_text)
    
    query = "What is the internet reimbursement limit?"
    response = rag.query(query, top_k=2)
    
    print(f"\nQuery: {response['question']}")
    print(f"\nRetrieved Chunks Count: {len(response['retrieved_chunks'])}")
    for r in response['retrieved_chunks']:
        print(f" - [{r['similarity_percentage']} Match] {r['chunk']['text']}")
    print(f"\nGenerated Answer:\n{response['generated_answer']}")
