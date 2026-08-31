# app/services/vector_store.py
# Qdrant services to add, update & archive
# semantic memory collection


from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

COLLECTION_NAME = "semantic_memories_v00"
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

        return [
            {
                "id": str(r.id),
                "score": r.score,
                "fact": r.payload.get("fact"),
                "subject": r.payload.get("subject"),
                "predicate": r.payload.get("predicate"),
                "object": r.payload.get("object"),  # Returned in dict
                "category": r.payload.get("category"),
                "created_at": r.payload.get("created_at"),
            }
            for r in response.points
        ]
