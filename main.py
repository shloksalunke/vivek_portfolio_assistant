import os
import sys
import asyncio
from typing import Optional
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

# Import from pipeline (NO MODIFICATIONS NEEDED)
from rag_pipeline import (
    chat, reset_memory, chat_history_store,
    llm, vectorstore, bm25, conversational_chain
)

# ========== MODELS ==========
class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    timestamp: str
    tokens_used: Optional[int] = None

class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    status: str

# ========== FASTAPI APP ==========
app = FastAPI(
    title="Vivek's Portfolio Assistant API",
    description="AI-powered chatbot for Vivek's portfolio",
    version="2.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json"
)

# ========== CORS CONFIGURATION ==========
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update with specific domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== STATIC FILES ==========
frontend_path = Path(__file__).parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# ========== API ENDPOINTS ==========

@app.get("/")
async def root():
    """Serve main frontend"""
    frontend_file = Path(__file__).parent / "frontend" / "index.html"
    if frontend_file.exists():
        return FileResponse(str(frontend_file))
    return {"message": "Frontend not found. Serve static files manually."}

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint - Call pipeline chat function"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    if len(request.query) > 5000:
        raise HTTPException(status_code=400, detail="Query too long (max 5000 chars)")
    
    try:
        # Call existing pipeline chat function
        answer = chat(request.query, request.session_id)
        
        return ChatResponse(
            answer=answer,
            session_id=request.session_id,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/api/reset/{session_id}")
async def reset_endpoint(session_id: str):
    """Reset chat history for a session"""
    try:
        reset_memory(session_id)
        return {
            "message": f"Session {session_id} cleared successfully",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions")
async def get_sessions():
    """Get active sessions info"""
    sessions = []
    for session_id, history in chat_history_store.items():
        msg_count = len(history.messages) if hasattr(history, 'messages') else 0
        sessions.append({
            "session_id": session_id,
            "message_count": msg_count,
            "status": "active"
        })
    return {"sessions": sessions, "total": len(sessions)}

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model": "llama-3.3-70b-versatile",
        "timestamp": datetime.now().isoformat(),
        "pipeline": "RAG with Hybrid Retrieval"
    }

@app.get("/api/info")
async def info():
    """Get assistant info"""
    return {
        "name": "Vivek's AI Assistant",
        "version": "2.0.0",
        "description": "Portfolio-focused conversational AI",
        "features": [
            "Hybrid retrieval (FAISS + BM25)",
            "Multi-turn conversations",
            "Session management",
            "RAG-powered responses"
        ],
        "contact": {
            "email": "vivekp9442@gmail.com",
            "linkedin": "https://linkedin.com/in/vivek-n-patil-153093304",
            "github": "https://github.com/vivekpatil220"
        }
    }

@app.get("/api/status")
async def status():
    """Get system status"""
    return {
        "status": "running",
        "components": {
            "llm": "operational",
            "vectorstore": "operational",
            "bm25": "operational",
            "memory": f"{len(chat_history_store)} active sessions"
        }
    }

# ========== ERROR HANDLERS ==========
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return {
        "error": "Internal server error",
        "detail": str(exc),
        "timestamp": datetime.now().isoformat()
    }

# ========== RUN SERVER ==========
if __name__ == "__main__":
    print("🚀 Starting Vivek's Portfolio Assistant API...")
    print("📍 Server: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/api/docs")
    print("🌐 Frontend: http://localhost:8000/")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
