# semantic.py
# Semantic extraction model

from enum import Enum

from pydantic import BaseModel, Field


class ExtractedFact(BaseModel):
    """
    Semantic extraction model with confidence score,
    tags (for indexing) & SPO triplet for deduplication.
    """

    fact: str = Field(
        description="Atomic, single-concept fact sentence (e.g., 'User prefers async FastAPI')"
    )
    category: str = Field(
        description="Category: 'preference', 'tech_stack', 'personal', 'constraint'"
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Relevant context tags for indexing (e.g., ['backend', 'python'])",
    )

    # SPO triplet
    subject: str = Field(
        description="The entity this fact belongs to (eg. 'user', 'friend', 'colleague')"
    )
    predicate: str = Field(
        description="Normalized key action or relation in UPPER_SNAKE_CASE (e.g., 'PREFERS_FRAMEWORK', 'USES_PORT')"
    )
    object: str = Field(description="Target entity or value (e.g., 'FastAPI', '5432')")


class MemoryExtractionResult(BaseModel):
    """List of semantic memories extracted: ExtractedFact"""

    facts: list[ExtractedFact] = Field(
        default_factory=list,
        description="List of extracted atomic facts. Empty if turn contains no durable facts.",
    )


class MemoryAction(str, Enum):
    """Memory actions for resolution"""

    ADD = "ADD"
    UPDATE = "UPDATE"
    MERGE = "MERGE"
    NOOP = "NOOP"


class ResolutionDecision(BaseModel):
    """Semantic memory resolution model"""

    action: MemoryAction = Field(
        description="The action to perform: ADD, UPDATE, MERGE, or NOOP."
    )
    target_memory_id: str | None = Field(
        default=None,
        description="The ID of the existing memory to UPDATE or MERGE (if applicable). Null for for ADD & NOOP",
    )
    resolved_fact: str | None = Field(
        default=None,
        description="The updated or merged fact text if action is UPDATE or MERGE. Null for ADD or NOOP.",
    )
    reasoning: str = Field(
        description="Brief explanation for why this resolution decision was chosen."
    )
