"""
Backend Web Server for Explainable RAG Interview Dashboard.
Provides API endpoints for document ingestion, vector chunk visualizer, top-K search, and prompt inspection.
Supports FastAPI if installed, with fallback to Python built-in http.server.
"""

import os
import json
import glob
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from rag_engine import ExplainableRAGPipeline

# Initialize RAG Pipeline
RAG = ExplainableRAGPipeline(chunk_size=300, chunk_overlap=40)

# Pre-load sample documents
SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_documents")
if os.path.exists(SAMPLE_DIR):
    for filepath in glob.glob(os.path.join(SAMPLE_DIR, "*.txt")):
        doc_name = os.path.basename(filepath).replace(".txt", "")
        with open(filepath, "r", encoding="utf-8") as f:
            RAG.ingest_document(doc_name, f.read())


class RAGHTTPRequestHandler(SimpleHTTPRequestHandler):
    """
    Custom HTTP Request Handler serving static web files and REST endpoints.
    """
    def __init__(self, *args, **kwargs):
        static_dir = os.path.join(os.path.dirname(__file__), "static")
        super().__init__(*args, directory=static_dir, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        
        if parsed.path == "/api/status":
            total_chunks = len(RAG.vector_store.chunks)
            docs = list(RAG.documents.keys())
            response_data = {
                "status": "online",
                "indexed_documents": docs,
                "total_chunks": total_chunks,
                "vector_dimension": RAG.embedder.vector_dim
            }
            self._send_json(response_data)
        elif parsed.path == "/api/chunks":
            # Return all chunks for visual inspector
            chunks_data = [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "text": c["text"],
                    "length": len(c["text"])
                }
                for c in RAG.vector_store.chunks
            ]
            self._send_json({"chunks": chunks_data})
        else:
            # Default static file serving
            if parsed.path == "/":
                self.path = "/index.html"
            super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
        
        try:
            payload = json.loads(body)
        except Exception:
            payload = {}

        if parsed.path == "/api/query":
            user_question = payload.get("question", "").strip()
            top_k = int(payload.get("top_k", 3))

            if not user_question:
                self._send_json({"error": "Question parameter is required"}, status=400)
                return

            result = RAG.query(user_question, top_k=top_k)
            self._send_json(result)

        elif parsed.path == "/api/ingest":
            doc_name = payload.get("doc_name", "user_doc").strip()
            content = payload.get("content", "").strip()

            if not content:
                self._send_json({"error": "Content cannot be empty"}, status=400)
                return

            res = RAG.ingest_document(doc_name, content)
            self._send_json(res)

        elif parsed.path == "/api/reset":
            RAG.reset_store()
            self._send_json({"message": "Vector store reset successfully"})

        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    def _send_json(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode("utf-8"))


def start_server(port: int = 8000):
    server_address = ("", port)
    httpd = HTTPServer(server_address, RAGHTTPRequestHandler)
    print(f"\n=======================================================")
    print(f"🚀 RAG Interview Dashboard Server Running!")
    print(f"👉 Open in Browser: http://localhost:{port}")
    print(f"=======================================================\n")
    httpd.serve_forever()


if __name__ == "__main__":
    start_server(8000)
