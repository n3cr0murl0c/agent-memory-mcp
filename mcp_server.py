import os
import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, PointVectors,
    Filter, FieldCondition, MatchValue,
)
import uvicorn

API_KEY = os.environ["MCP_API_KEY"].encode()
QDRANT_HOST = os.environ.get("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
DEFAULT_USER = os.environ.get("DEFAULT_USER", "user")
COLLECTION = "agent_memories"
VECTOR_DIM = 384  # BAAI/bge-small-en-v1.5

embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def _ensure_collection():
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )


def _embed(text: str) -> list[float]:
    return list(next(embedder.embed([text])))


# DNS rebinding protection disabled — Bearer token auth secures the endpoint instead.
# Required when accessing via Tailscale or any non-localhost host.
mcp = FastMCP(
    "agent-memory",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@mcp.tool()
def add_memory(content: str, agent_id: str = "claude", user_id: str = DEFAULT_USER) -> str:
    """Store a memory. Tag with agent_id to identify which agent saved it."""
    _ensure_collection()
    mid = str(uuid.uuid4())
    qdrant.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(
            id=mid, vector=_embed(content),
            payload={"content": content, "agent_id": agent_id, "user_id": user_id,
                     "created_at": datetime.now(timezone.utc).isoformat()},
        )],
    )
    return f"Stored memory {mid}"


@mcp.tool()
def search_memory(query: str, agent_id: str = "claude", user_id: str = DEFAULT_USER, limit: int = 5) -> str:
    """Search memories semantically. Returns the most relevant stored memories."""
    _ensure_collection()
    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=_embed(query),
        query_filter=Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]),
        limit=limit, with_payload=True,
    ).points
    if not results:
        return "No relevant memories found."
    return json.dumps(
        [{"id": str(r.id), "memory": r.payload["content"],
          "score": round(r.score, 3), "agent": r.payload.get("agent_id")} for r in results],
        ensure_ascii=False, indent=2,
    )


@mcp.tool()
def get_all_memories(agent_id: Optional[str] = None, user_id: str = DEFAULT_USER) -> str:
    """List all stored memories, optionally filtered by agent_id."""
    _ensure_collection()
    conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    if agent_id:
        conditions.append(FieldCondition(key="agent_id", match=MatchValue(value=agent_id)))
    results, _ = qdrant.scroll(
        collection_name=COLLECTION,
        scroll_filter=Filter(must=conditions),
        limit=100, with_payload=True,
    )
    if not results:
        return "No memories stored yet."
    return json.dumps(
        [{"id": str(r.id), "memory": r.payload["content"],
          "agent": r.payload.get("agent_id"), "created_at": r.payload.get("created_at")} for r in results],
        ensure_ascii=False, indent=2,
    )


@mcp.tool()
def delete_memory(memory_id: str) -> str:
    """Delete a specific memory by its ID."""
    qdrant.delete(collection_name=COLLECTION, points_selector=[memory_id])
    return f"Deleted memory {memory_id}"


@mcp.tool()
def update_memory(memory_id: str, new_content: str) -> str:
    """Update the content of an existing memory."""
    qdrant.set_payload(collection_name=COLLECTION, payload={"content": new_content}, points=[memory_id])
    qdrant.update_vectors(
        collection_name=COLLECTION,
        points=[PointVectors(id=memory_id, vector=_embed(new_content))],
    )
    return f"Updated memory {memory_id}"


mcp_asgi = mcp.streamable_http_app()

HEALTH_RESPONSE_START = {"type": "http.response.start", "status": 200,
                          "headers": [[b"content-type", b"text/plain"]]}
HEALTH_RESPONSE_BODY = {"type": "http.response.body", "body": b"ok"}
UNAUTH_START = {"type": "http.response.start", "status": 401,
                "headers": [[b"content-type", b"text/plain"]]}
UNAUTH_BODY = {"type": "http.response.body", "body": b"Unauthorized"}


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        await mcp_asgi(scope, receive, send)
        return

    if scope["type"] == "http":
        path = scope.get("path", "")
        if path == "/health":
            await send(HEALTH_RESPONSE_START)
            await send(HEALTH_RESPONSE_BODY)
            return
        headers = {k: v for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", b"")
        expected = b"Bearer " + API_KEY
        if auth != expected:
            await send(UNAUTH_START)
            await send(UNAUTH_BODY)
            return

    await mcp_asgi(scope, receive, send)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")
