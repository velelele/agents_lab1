import asyncio
from functools import lru_cache
from threading import Lock

from lab_flow.agent import ask

_init_lock = Lock()


@lru_cache(maxsize=1)
def knowledge_base():
    from src.rag_knowledge import RAGKnowledgeBase
    return RAGKnowledgeBase()


def retrieve(query):
    # Chroma registers a shared client before its Rust backend is ready.
    with _init_lock:
        db = knowledge_base()
    return [hit for hit in db.search(query) if hit["similarity"] >= db.min_similarity]


async def knowledge(packet):
    query = packet["text"]
    hits = await asyncio.to_thread(retrieve, query)
    if not hits:
        return "В справочниках нет подходящей статьи."
    context = "\n".join(hit["document"] for hit in hits)
    answer = await ask("Ответь кратко по-русски только по справке. Если ответа нет, скажи об этом.",
                       f"Справка:\n{context}\nВопрос: {query}")
    sources = dict.fromkeys(hit["source"] for hit in hits)
    return answer + "\n\nИсточник: " + ", ".join(sources)
