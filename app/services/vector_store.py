# app/services/vector_store.py
# Qdrant services to add, update & archive
# semantic memory collection


import uuid
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.semantic import ExtractedFact

COLLECTION_NAME = "tmp_semantic_memories_v00"
logger = get_logger(__name__)


class VectorStoreService:
    def __init__(
        self,
        settings: Settings | None = None,
        openai_client: OpenAI | None = None,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.openai_client = openai_client or OpenAI(
            api_key=self.settings.OPENAI_API_KEY
        )
        self.qdrant_client = qdrant_client or QdrantClient(
            host=self.settings.QDRANT_HOST,
            port=self.settings.QDRANT_PORT,
        )
        self._ensure_collection_exists()

    def _ensure_collection_exists(
        self,
    ) -> None:
        """Checks if collection exists, else creates a new collection"""
        collections_list = [
            coll.name for coll in self.qdrant_client.get_collections().collections
        ]
        if COLLECTION_NAME not in collections_list:
            logger.info("Creating Qdrant collection: %s", COLLECTION_NAME)
            self.qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.settings.VECTOR_SIZE, distance=Distance.COSINE
                ),
            )

    def generate_embeddings(self, text: str) -> list[float]:
        """Generates dense vector embedding for text"""
        response = self.openai_client.embeddings.create(
            input=text,
            model=self.settings.EMBEDDING_MODEL,
        )
        return response.data[0].embedding

    def search_similar_memories(
        self, user_id: str, fact_text: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Find candidate memories for a specific user"""
        query_vector = self.generate_embeddings(fact_text)

        query_filter = Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                FieldCondition(key="status", match=MatchValue(value="active")),
            ]
        )

        response = self.qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        similar_memories: list[dict[str, Any]] = []

        for r in response.points:
            payload = r.payload or {}
            similar_memories.append(
                {
                    "id": str(r.id),
                    "score": r.score,
                    "fact": payload.get("fact"),
                    "subject": payload.get("subject"),
                    "predicate": payload.get("predicate"),
                    "object": payload.get("object"),
                    "category": payload.get("category"),
                    "created_at": payload.get("created_at"),
                }
            )

        return similar_memories

    def insert_fact(
        self, user_id: str, fact: ExtractedFact, session_id: str | None = None
    ) -> str:
        """Insert fact into vector store"""
        point_id = str(uuid.uuid4())
        vector = self.generate_embeddings(text=fact.fact)
        now_iso = datetime.now(timezone.utc).isoformat()

        payload = {
            "user_id": user_id,
            "session_id": session_id or "",
            "fact": fact.fact,
            "subject": fact.subject,
            "predicate": fact.predicate,
            "object": fact.object,
            "category": fact.category,
            "confidence": fact.confidence,
            "status": "active",
            "created_at": now_iso,
            "updated_at": now_iso,
        }

        self.qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        logger.info("Inserted new fact [%s] for user: [%s]", point_id, user_id)
        return point_id

    def update_memory_status(self, point_id: str, status: str) -> None:
        """Update the status of a memory unit"""
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {"status": status, "updated_at": now_iso}

        self.qdrant_client.set_payload(
            collection_name=COLLECTION_NAME, payload=payload, points=[point_id]
        )
        logger.info("Updated status of memory point [%s] to %s", point_id, status)


# Private module var to hold a single shared instance
_vector_store_service_instance: VectorStoreService | None = None


def get_vector_store_service() -> VectorStoreService:
    """Helper factory for instantiating the service"""
    global _vector_store_service_instance
    if _vector_store_service_instance is None:
        _vector_store_service_instance = VectorStoreService()

    return _vector_store_service_instance
