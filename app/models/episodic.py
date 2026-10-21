# app/models/episodic.py
# Episodic extraction model

from pydantic import BaseModel, Field


class ExtractedEvent(BaseModel):
    summary: str = Field(
        description="A concise summary of the episodic event or occurrence."
    )
    timestamp_context: str = Field(
        description="Relative or absolute time mentioned (e.g., 'last Tuesday', 'yesterday morning', 'session start')."
    )
    participants: list[str] = Field(
        description="Entities or actors involved in the event."
    )
    significance: str = Field(
        description="Why this event matters for the user's timeline."
    )


class EpisodeExtractionResult(BaseModel):
    events: list[ExtractedEvent] = Field(
        description="List of episodic events extracted from the dialogue turn."
    )
