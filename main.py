from __future__ import annotations
from pathlib import Path
from typing import List,Dict
import uuid
from utils.model_loader import ModelLoader
from pydantic import BaseModel
from src.data_ingestion import ChatIngester
from src.retriever import ConverstionalRag
from fastapi import FastAPI,File,UploadFile,Request,HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from langchain_core.messages import HumanMessage,AIMessage
from model.model import UploadResponce,ChatRequest,ChatResponce
from utils.document_ops import FastapiFileAdapter


app = FastAPI(title="MultiDocChat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Basedir = Path(__file__).resolve().parent
app.mount("/static",StaticFiles(directory=str(Basedir / "static")),name="static")
template = Jinja2Templates(directory=str(Basedir / "templates"))

SESSIONS: Dict[str,List[dict]] = {}

model = ModelLoader()
embedding = model.load_embedding()

def build_history(messages: List[dict]):
    history = []
    for m in messages:
        if m['role'] == 'user':
            history.append(HumanMessage(content=m['content']))
        else:
            history.append(AIMessage(content=m['content']))
    
    return history

@app.get("/",response_class=HTMLResponse)
def home(request:Request) -> HTMLResponse:
    return template.TemplateResponse(request,"index.html",{"request":request})


@app.post("/upload",response_model=UploadResponce)
async def upload(files: UploadFile=File(..., description="Upload one or more files")) ->UploadResponce:
    if not files:
        raise HTTPException(400,"No file uploaded")
    
    wraped = FastapiFileAdapter(files)
    session_id = str(uuid.uuid4())
    base_dir = f"data/{session_id}"
    index_dir = f"faiss_index/{session_id}"

    ingester = ChatIngester(base_dir,index_dir)
    await ingester.ingest(wraped,embedding)
    SESSIONS[session_id] = []

    return UploadResponce(session_id=session_id, indexed=True, message="Indexing complete with MMR")


@app.post("/chat",response_model=ChatResponce)
async def chat(req:ChatRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(400, "Invalid session_id")
        
    if not req.message.strip():
        raise HTTPException(400, "Empty message")
    
    index_path = f"faiss_index/{req.session_id}"

    rag = ConverstionalRag()
    rag.load_retriever(index_path,embedding)
    rag.build_chain()
    history = build_history(SESSIONS[req.session_id])

    answer = rag.ask(
        question=req.message,
        chat_history=history
    )

    SESSIONS[req.session_id].extend([
        {"role": "user","content": req.message},
        {"role": "assistant","content": answer}
    ])

    return {"answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main.py",host="0.0.0.0",port=8000,reload=True)