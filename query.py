import os
import datetime
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from chromadb import PersistentClient

from utils import format_response_with_citations

# Load .env and initialize OpenAI + Chroma
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Unified Chroma path and collection name
chroma_client = PersistentClient(path="/tmp/chroma_store")
collection = chroma_client.get_or_create_collection("cocktailgpt")

LOCALE = os.environ.get("LOCALE", "en-GB")
RESPONSE_DETAIL = os.environ.get("RESPONSE_DETAIL", "double")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4-turbo")
OPENAI_MAX_TOKENS = int(os.environ.get("OPENAI_MAX_TOKENS", "900"))


def _results_to_sources(results: Dict[str, Any]) -> List[str]:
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


def _build_context(results: Dict[str, Any]) -> str:
    docs = results.get("documents") or [[]]
    metas = results.get("metadatas") or [[]]
    rows = []
    for i, (doc, meta) in enumerate(zip(docs[0], metas[0]), start=1):
        src = meta.get("source") if isinstance(meta, dict) else "Unknown"
        ch = meta.get("chunk") if isinstance(meta, dict) else None
        head = f"[{i}] {src}" + (f" (chunk {ch})" if ch is not None else "")
        rows.append(f"{head}\n{doc.strip()}")
    return "\n\n".join(rows)


def _make_system_prompt() -> str:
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


def ask(question: str, message_history: List[Dict[str, str]] | None = None, return_dict: bool = False):
    question = (question or "").strip()
    history = message_history or []
    if not question:
        raise ValueError("Question is required")

    results = collection.query(
        query_texts=[question],
        n_results=5,
        include=["documents", "metadatas"]
    )

    context_block = _build_context(results)
    sys_msg = _make_system_prompt()

    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for m in history[-8:]:
        r = m.get("role")
        c = m.get("content")
        if r in ("user", "assistant") and isinstance(c, str):
            msgs.append({"role": r, "content": c})
    msgs.append({"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"})

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=msgs,
        temperature=0.2,
        max_tokens=OPENAI_MAX_TOKENS,
    )

    answer = response.choices[0].message.content.strip()
    sources = _results_to_sources(results)
    answer_with_block = format_response_with_citations(answer, results)

    with open("query_log.jsonl", "a") as log:
        log.write(f"{datetime.datetime.utcnow().isoformat()} {question}\n")

    if return_dict:
        return {
            "answer": answer,
            "answer_with_sources": answer_with_block,
            "sources": sources,
            "results": results,
        }

    return answer_with_block


def ask_loop():
    print(f"🌐 Railway: {os.environ.get('RAILWAY_ENVIRONMENT') == 'true'} · SKIP_INGEST: {os.environ.get('SKIP_INGEST')}")
    print(f"🧮 Chroma collection count: {collection.count()}")
    while True:
        user_input = input("Ask CocktailGPT (or type 'exit'): ").strip()
        if user_input.lower() in ["exit", "quit"]:
            break
        print(ask(user_input))

if __name__ == "__main__":
    ask_loop()
