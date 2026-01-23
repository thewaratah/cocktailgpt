import os
import io
import zipfile
import shutil
import json
from datetime import datetime
from typing import List, Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Path
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from chromadb import PersistentClient
from openai import OpenAI

# Optional helpers you already have
from ingest_local import LocalIngestion
from zip_chroma import zip_chroma_store
from utils import format_response_with_citations
from database import db

# ---------- Env / Paths ----------
load_dotenv()

# Behaviour controls (you can override via Railway env vars if you want)
# Keep UK English always; metric units; ~2x detail
LOCALE = os.environ.get("LOCALE", "en-GB")
RESPONSE_DETAIL = os.environ.get("RESPONSE_DETAIL", "double")  # "default" | "double"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4-turbo")
OPENAI_MAX_TOKENS = int(os.environ.get("OPENAI_MAX_TOKENS", "900"))  # allow longer answers

SKIP_INGEST = os.environ.get("SKIP_INGEST", "1") == "1"

CHROMA_PATH = "/tmp/chroma_store"
UPLOAD_PARTS_DIR = "/tmp/upload_parts"
ZIP_PATH = "/tmp/chroma_store.zip"

os.makedirs(CHROMA_PATH, exist_ok=True)
os.makedirs(UPLOAD_PARTS_DIR, exist_ok=True)

print(f"✅ API starting | LOCALE={LOCALE} | DETAIL={RESPONSE_DETAIL} | MODEL={OPENAI_MODEL} | MAX_TOKENS={OPENAI_MAX_TOKENS} | SKIP_INGEST={SKIP_INGEST}")

# ---------- Chroma client (global) ----------
client = PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("cocktailgpt")

# ---------- OpenAI client (global) ----------
openai_api_key = os.getenv("OPENAI_API_KEY")
oa = OpenAI(api_key=openai_api_key)

# ---------- Optional ingestion on boot ----------
if not SKIP_INGEST:
    print("🚀 Ingesting from local documents...")
    try:
        ingestion = LocalIngestion(chroma_path=CHROMA_PATH)
        ingestion.ingest_directory(force=False)
    except Exception as e:
        print(f"❌ Ingest failed: {e}")
else:
    print("⏩ SKIP_INGEST=1, skipping ingestion on boot.")

# ---------- FastAPI ----------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten if you want to lock to Softr domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Helpers ----------
def reopen_collection() -> bool:
    """Reopen Chroma after replacing /tmp/chroma_store."""
    global client, collection
    try:
        client = PersistentClient(path=CHROMA_PATH)
        collection = client.get_or_create_collection("cocktailgpt")
        return True
    except Exception as e:
        print(f"❌ reopen_collection failed: {e}")
        return False


def results_to_sources(results: Dict[str, Any]) -> List[str]:
    """Convert Chroma query results to a flat list of 'filename (chunk N)' strings."""
    metas = results.get("metadatas") or []
    if not metas:
        return []
    seen = set()
    out: List[str] = []
    for m in metas[0]:
        source = None
        chunk = None
        if isinstance(m, dict):
            source = m.get("source") or m.get("path") or "Unknown"
            chunk = m.get("chunk")
        elif isinstance(m, str):
            source = m
        label = f"{source}" if chunk is None else f"{source} (chunk {chunk})"
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def build_context_from_results(results: Dict[str, Any]) -> str:
    """Build a quoted context block from the top documents returned by Chroma."""
    docs = results.get("documents") or [[]]
    metas = results.get("metadatas") or [[]]
    rows = []
    for i, (doc, meta) in enumerate(zip(docs[0], metas[0]), start=1):
        src = meta.get("source") if isinstance(meta, dict) else "Unknown"
        ch = meta.get("chunk") if isinstance(meta, dict) else None
        head = f"[{i}] {src}" + (f" (chunk {ch})" if ch is not None else "")
        body = doc.strip()
        rows.append(f"{head}\n{body}")
    return "\n\n".join(rows)


def make_system_prompt() -> str:
    """System prompt that enforces UK English and ~2x detail."""
    base = (
        "You are CocktailGPT, a precise assistant for cocktails, flavour, and food science.\n"
        f"- Use {LOCALE} spelling and grammar (UK English).\n"
        "- Use metric units (mL, grams, °C) by default; include imperial only if the source uses it explicitly.\n"
        "- Use ingredient and technique names faithfully as written in the sources.\n"
        "- If the answer is not present in the provided context, say you don't know.\n"
        "- Always stay faithful to the context; do not invent sources.\n"
    )
    if RESPONSE_DETAIL.lower() == "double":
        base += (
            "\nDetail & structure:\n"
            "- Provide approximately twice the normal detail.\n"
            "- When relevant, add two short sections at the end:\n"
            "  * Why it matters — one or two sentences that explain the practical significance.\n"
            "  * Practical tips — concise, actionable pointers a bartender or chef can use immediately.\n"
        )
    return base


# ---------- Routes ----------
@app.get("/")
def root():
    return JSONResponse(content={
        "message": "CocktailGPT",
        "info": "FastAPI backend with Chroma; UK English + detailed responses enabled"
    })


@app.get("/health")
def health():
    try:
        _ = client.list_collections()  # touch to avoid stale handle
        count = collection.count()
        return {"status": "ok", "chroma_count": count, "locale": LOCALE, "detail": RESPONSE_DETAIL}
    except Exception as e:
        return {"status": "fail", "error": str(e)}


@app.get("/debug/chroma-dir")
def check_chroma_dir():
    if not os.path.exists(CHROMA_PATH):
        return {"exists": False}
    files = [os.path.join(CHROMA_PATH, f) for f in os.listdir(CHROMA_PATH)]
    return {"exists": True, "files": files}


@app.get("/debug/collections")
def list_collections():
    try:
        cols = client.list_collections()
        return {
            "status": "ok",
            "collections": [{"name": c.name, "count": client.get_collection(c.name).count()} for c in cols]
        }
    except Exception as e:
        return {"status": "fail", "error": str(e)}


# ---------- RAG: Ask ----------
@app.post("/ask")
def ask(payload: Dict[str, Any]):
    """
    Body: {
      "question": str,
      "session_id": Optional[str],  -- for conversation memory
      "history": Optional[List[{"role":"user"|"assistant","content":str}]]
    }
    Returns: {
      "response": str,
      "sources": [str, ...],
      "message_id": int,  -- for feedback
      "conversation_id": int
    }
    """
    try:
        question: str = (payload or {}).get("question", "").strip()
        session_id: str = (payload or {}).get("session_id", f"session_{datetime.now().timestamp()}")
        history = (payload or {}).get("history") or []

        if not question:
            return JSONResponse(status_code=400, content={"error": "Question is required."})

        # Get or create conversation
        conversation_id = db.get_or_create_conversation(session_id)

        # Save user message
        user_message_id = db.add_message(
            conversation_id=conversation_id,
            role="user",
            content=question
        )

        # Query Chroma
        results = collection.query(
            query_texts=[question],
            n_results=5,
            include=["documents", "metadatas"]
        )

        # Log analytics
        db.log_event("query", {
            "question": question,
            "num_results": len(results.get("documents", [[]])[0]),
            "session_id": session_id
        })

        # Build prompt with retrieved context
        context_block = build_context_from_results(results)
        sys_msg = make_system_prompt()

        msgs = [{"role": "system", "content": sys_msg}]
        # Optionally include a little recent history to keep style consistent
        for m in history[-8:]:
            r = m.get("role")
            c = m.get("content")
            if r in ("user", "assistant") and isinstance(c, str):
                msgs.append({"role": r, "content": c})
        msgs.append({"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"})

        # Call OpenAI
        completion = oa.chat.completions.create(
            model=OPENAI_MODEL,
            messages=msgs,
            temperature=0.2,
            max_tokens=OPENAI_MAX_TOKENS,
        )
        answer = completion.choices[0].message.content.strip()

        # Build structured sources list
        sources = results_to_sources(results)

        # Save assistant message
        assistant_message_id = db.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            sources=sources,
            metadata={
                "model": OPENAI_MODEL,
                "tokens": completion.usage.total_tokens if completion.usage else None,
                "temperature": 0.2
            }
        )

        # Also create a '📚 Sources:' block for legacy clients (fallback)
        answer_with_block = format_response_with_citations(answer, results)

        return {
            "response": answer_with_block,   # includes '📚 Sources:' fallback
            "sources": sources,              # preferred by the Streamlit UI
            "message_id": assistant_message_id,
            "conversation_id": conversation_id,
            "session_id": session_id
        }

    except Exception as e:
        db.log_event("error", {"error": str(e), "question": question})
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


# ---------- Export / Maintenance ----------
@app.get("/zip-chroma")
def zip_route():
    try:
        zip_chroma_store()
        return JSONResponse(content={"status": "ok", "stdout": f"✅ Zipped to {ZIP_PATH}", "stderr": ""})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@app.get("/export-chroma")
def export_chroma():
    if os.path.exists(ZIP_PATH):
        return FileResponse(ZIP_PATH, filename="chroma_store.zip", media_type="application/zip")
    return JSONResponse(status_code=404, content={"error": "Vectorstore ZIP not found."})


@app.post("/upload-chroma")
async def upload_chroma(file: UploadFile = File(...)):
    try:
        with open(ZIP_PATH, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        size = os.path.getsize(ZIP_PATH)
        return {"status": "ok", "message": f"Uploaded to {ZIP_PATH}", "size": size}
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@app.post("/upload-chroma-part/{part_num}")
async def upload_chroma_part(part_num: int = Path(..., ge=1), file: UploadFile = File(...)):
    try:
        part_path = os.path.join(UPLOAD_PARTS_DIR, f"chroma_store_part{part_num}.zip")
        with open(part_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        size = os.path.getsize(part_path)
        return {"status": "ok", "message": f"Saved part {part_num} to {part_path}", "size": size}
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@app.post("/assemble-uploaded-zip")
def assemble_uploaded_zip():
    """Concatenate chroma_store_partN.zip (N ascending) -> /tmp/chroma_store.zip."""
    try:
        parts = [p for p in os.listdir(UPLOAD_PARTS_DIR) if p.startswith("chroma_store_part") and p.endswith(".zip")]
        if not parts:
            return JSONResponse(status_code=400, content={"error": "No parts found in /tmp/upload_parts"})

        def part_index(name: str) -> int:
            base = os.path.splitext(name)[0]
            return int(base.replace("chroma_store_part", ""))

        parts_sorted = sorted(parts, key=part_index)

        with open(ZIP_PATH, "wb") as out:
            for p in parts_sorted:
                with open(os.path.join(UPLOAD_PARTS_DIR, p), "rb") as src:
                    shutil.copyfileobj(src, out)

        size = os.path.getsize(ZIP_PATH)

        try:
            with zipfile.ZipFile(ZIP_PATH, "r") as zf:
                _ = zf.namelist()
        except Exception as ze:
            return JSONResponse(status_code=500, content={"status": "error", "error": f"ZIP verify failed: {ze}"})

        return {"status": "ok", "message": f"Assembled {len(parts_sorted)} parts → {ZIP_PATH}", "size": size}
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@app.post("/force-restore")
def force_restore():
    """Delete /tmp/chroma_store, unzip /tmp/chroma_store.zip into it, reopen collection."""
    try:
        if not os.path.exists(ZIP_PATH):
            return JSONResponse(status_code=400, content={"error": f"No {ZIP_PATH} present."})

        if os.path.exists(CHROMA_PATH):
            shutil.rmtree(CHROMA_PATH)
        os.makedirs(CHROMA_PATH, exist_ok=True)

        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(CHROMA_PATH)

        ok = reopen_collection()
        if not ok:
            return JSONResponse(status_code=500, content={"status": "error", "error": "Failed to reopen collection"})

        count = collection.count()
        return {"status": "ok", "message": "Restored Chroma from ZIP", "count": count}
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@app.get("/export-chroma-part/{part_num}")
def export_chroma_chunk(part_num: int = Path(..., ge=1)):
    file_path = f"/tmp/chroma_store_part{part_num}.zip"
    if os.path.exists(file_path):
        return FileResponse(file_path, filename=f"chroma_store_part{part_num}.zip", media_type="application/zip")
    return JSONResponse(status_code=404, content={"error": f"Part {part_num} not found."})


# ---------- Learning & Feedback Endpoints ----------

@app.post("/feedback/rating")
def add_rating(payload: Dict[str, Any]):
    """
    Add thumbs up/down rating to a message.
    Body: { "message_id": int, "rating": int (1-5) }
    """
    try:
        message_id = payload.get("message_id")
        rating = payload.get("rating")

        if not message_id or rating is None:
            return JSONResponse(status_code=400, content={"error": "message_id and rating required"})

        if not (1 <= rating <= 5):
            return JSONResponse(status_code=400, content={"error": "rating must be 1-5"})

        feedback_id = db.add_feedback(
            message_id=message_id,
            feedback_type="rating",
            rating=rating
        )

        # Track knowledge gap if low rating
        if rating <= 2:
            # Get the message to extract question
            with db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT m.content, m.sources
                    FROM messages m
                    WHERE m.id = ?
                """, (message_id,))
                row = cursor.fetchone()
                if row:
                    # Find the user question (previous message)
                    cursor.execute("""
                        SELECT content FROM messages
                        WHERE conversation_id = (
                            SELECT conversation_id FROM messages WHERE id = ?
                        )
                        AND id < ?
                        AND role = 'user'
                        ORDER BY id DESC
                        LIMIT 1
                    """, (message_id, message_id))
                    user_msg = cursor.fetchone()
                    if user_msg:
                        sources = json.loads(row['sources']) if row['sources'] else []
                        db.add_knowledge_gap(
                            question=user_msg['content'],
                            attempted_sources=sources,
                            priority=3 if rating == 1 else 2
                        )

        return {"status": "ok", "feedback_id": feedback_id}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/feedback/correction")
def add_correction(payload: Dict[str, Any]):
    """
    Add a correction to a message.
    Body: { "message_id": int, "correction": str, "reason": str }
    """
    try:
        message_id = payload.get("message_id")
        correction = payload.get("correction")
        reason = payload.get("reason", "")

        if not message_id or not correction:
            return JSONResponse(status_code=400, content={"error": "message_id and correction required"})

        feedback_id = db.add_feedback(
            message_id=message_id,
            feedback_type="correction",
            correction_text=correction,
            reason=reason
        )

        # Log as high-priority learning opportunity
        db.log_event("correction_submitted", {
            "message_id": message_id,
            "has_correction": True
        })

        return {"status": "ok", "feedback_id": feedback_id}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/feedback/source-rating")
def rate_source(payload: Dict[str, Any]):
    """
    Rate a source's helpfulness.
    Body: { "message_id": int, "source_name": str, "rating": int (-1, 0, 1) }
    """
    try:
        message_id = payload.get("message_id")
        source_name = payload.get("source_name")
        rating = payload.get("rating")

        if not all([message_id, source_name, rating is not None]):
            return JSONResponse(status_code=400, content={"error": "message_id, source_name, and rating required"})

        if rating not in [-1, 0, 1]:
            return JSONResponse(status_code=400, content={"error": "rating must be -1, 0, or 1"})

        rating_id = db.add_source_rating(
            message_id=message_id,
            source_name=source_name,
            rating=rating
        )

        return {"status": "ok", "rating_id": rating_id}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/conversations")
def list_conversations(limit: int = 50):
    """List recent conversations."""
    try:
        conversations = db.list_conversations(limit=limit)
        return {"status": "ok", "conversations": conversations}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/conversations/{session_id}")
def get_conversation(session_id: str):
    """Get a specific conversation with all messages."""
    try:
        conv = db.get_conversation(session_id)
        if not conv:
            return JSONResponse(status_code=404, content={"error": "Conversation not found"})

        messages = db.get_conversation_messages(conv['id'])
        conv['messages'] = messages

        return {"status": "ok", "conversation": conv}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/analytics")
def get_analytics(days: int = 7):
    """Get analytics summary."""
    try:
        summary = db.get_analytics_summary(days=days)
        top_sources = db.get_top_sources(limit=10)
        knowledge_gaps = db.get_knowledge_gaps(resolved=False, limit=20)

        return {
            "status": "ok",
            "summary": summary,
            "top_sources": top_sources,
            "knowledge_gaps": knowledge_gaps
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/learning/knowledge-gaps")
def get_learning_opportunities():
    """Get unresolved knowledge gaps for learning."""
    try:
        gaps = db.get_knowledge_gaps(resolved=False, limit=50)
        return {"status": "ok", "knowledge_gaps": gaps}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/learning/resolve-gap/{gap_id}")
def resolve_gap(gap_id: int):
    """Mark a knowledge gap as resolved."""
    try:
        db.resolve_knowledge_gap(gap_id)
        return {"status": "ok", "message": f"Gap {gap_id} marked as resolved"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ---------- Document Management ----------

@app.post("/ingest/trigger")
def trigger_ingestion(force: bool = False):
    """Manually trigger document ingestion."""
    try:
        ingestion = LocalIngestion(chroma_path=CHROMA_PATH)
        ingestion.ingest_directory(force=force)
        stats = ingestion.get_stats()
        return {"status": "ok", "message": "Ingestion complete", "stats": stats}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/ingest/sources")
def list_sources():
    """List all ingested document sources."""
    try:
        ingestion = LocalIngestion(chroma_path=CHROMA_PATH)
        sources = ingestion.list_sources()
        return {"status": "ok", "sources": sources}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/ingest/source/{filename}")
def remove_source(filename: str):
    """Remove a source from the knowledge base."""
    try:
        ingestion = LocalIngestion(chroma_path=CHROMA_PATH)
        ingestion.remove_source(filename)
        return {"status": "ok", "message": f"Removed {filename}"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
