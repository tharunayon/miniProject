"""
Single Command Launcher for Explainable RAG Interview Demo.
Run this script to start the web dashboard server.
"""

import sys
import os
import webbrowser
from app import start_server

if __name__ == "__main__":
    port = 8000
    print("\n=======================================================")
    print(" ⚡ Launching Explainable RAG Model Dashboard...")
    print("=======================================================")
    
    # Try opening default browser automatically
    try:
        webbrowser.open(f"http://localhost:{port}")
    except Exception:
        pass

    start_server(port)
