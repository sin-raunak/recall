# app/services/memory_resolver.py
# Memory status resolution service

from typing import Any

from openai import OpenAI

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.semantic import ExtractedFact, MemoryAction, ResolutionDecision
from app.services.vector_store import VectorStoreService, get_vector_store_service

logger = get_logger(__name__)
curr_prompt_ver = "resolver_v1"


class MemoryResolverService:
    """Memory status resolution service"""

    def __init__(
        self,
        settings: Settings | None = None,
        openai_client: OpenAI | None = None,
        vector_store_svc: VectorStoreService | None = None,
    ):
        self.settings = settings or get_settings()
        self.openai_client = openai_client or OpenAI(
            api_key=self.settings.OPENAI_API_KEY
        )
        self.system_prompt = self.settings.load_prompt(prompt_ver=curr_prompt_ver)
        self.vector_store_svc = vector_store_svc or get_vector_store_service()

    def resolve_memory(
        self,
        user_id: str,
        extracted_fact: ExtractedFact,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve status for incoming memories"""
        candidates = self.vector_store_svc.search_similar_memories(
            user_id=user_id, fact_text=extracted_fact.fact, limit=3
        )

        top_score = candidates[0]["score"] if candidates else 0.0

        # No simialr memories found: Add new memory
        if not candidates or top_score <= self.settings.SIMILARITY_THRESHOLD:
            logger.info(
                "No candidates above threshold %.2f (top score: %.2f) for user %s. Adding directly.",
                self.settings.SIMILARITY_THRESHOLD,
                top_score,
                user_id,
            )
            point_id = self.vector_store_svc.insert_fact(
                user_id=user_id, fact=extracted_fact, session_id=session_id
            )
            return {
                "point_id": point_id,
                "action": MemoryAction.ADD,
                "reason": f"No candidate memory exceeded threshold ({top_score:.2f} < {self.settings.SIMILARITY_THRESHOLD}); inserted directly.",
            }

        # LLM resolution
        candidate_text = "\n".join(
            [
                f'- ID: {c["id"]} | Fact: "{c["fact"]}" | Subject, Predicate, Object Triple: ({c["subject"]} -> {c["predicate"]} -> {c["object"]})'
                for c in candidates
            ]
        )

        user_prompt = (
            f"NEW FACT TO PROCESS:\n"
            f'- Fact: "{extracted_fact.fact}"\n'
            f"- Triple: ({extracted_fact.subject} -> {extracted_fact.predicate} -> {extracted_fact.object})\n"
            f"- Category: {extracted_fact.category}\n\n"
            f"EXISTING CANDIDATE MEMORIES:\n"
            f"{candidate_text}"
        )

        response = self.openai_client.beta.chat.completions.parse(
            model=self.settings.REASONING_MODEL,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=ResolutionDecision,
            temperature=0.0,
        )

        decision: ResolutionDecision = response.choices[0].message.parsed

        logger.info(
            "LLM decision for user %s: fact: %s is: %s",
            user_id,
            extracted_fact.fact,
            decision.action,
        )

        # Decision: NOOP, no change to memory
        if decision.action == MemoryAction.NOOP:
            return {
                "action": MemoryAction.NOOP.value,
                "target_memory_id": decision.target_memory_id,
                "reasoning": decision.reasoning,
            }

        # Decision: UPDATE, MERGE, archive old memory, create new
        if decision.action in (MemoryAction.UPDATE, MemoryAction.MERGE):
            if decision.target_memory_id:
                self.vector_store_svc.update_memory_status(
                    point_id=decision.target_memory_id, status="archived"
                )

            # Updated fact object
            updated_fact_text = decision.resolved_fact or extracted_fact.fact
            updated_fact_obj = ExtractedFact(
                fact=updated_fact_text,
                subject=extracted_fact.subject,
                predicate=extracted_fact.predicate,
                object=extracted_fact.object,
                category=extracted_fact.category,
                confidence=extracted_fact.confidence,
            )

            new_point_id = self.vector_store_svc.insert_fact(
                user_id=user_id, fact=updated_fact_obj, session_id=session_id
            )
            return {
                "action": decision.action.value,
                "archived_memory_id": decision.target_memory_id,
                "new_point_id": new_point_id,
                "reasoning": decision.reasoning,
            }

        # All conditions met, Decision: ADD, insert fact
        new_point_id = self.vector_store_svc.insert_fact(
            user_id=user_id,
            fact=extracted_fact,
            session_id=session_id,
        )

        return {
            "action": MemoryAction.ADD.value,
            "point_id": new_point_id,
            "reasoning": decision.reasoning,
        }


# Private module var to hold a single shared instance
_memory_resolver_service_instance: MemoryResolverService | None = None


def get_memory_resolver_service() -> MemoryResolverService:
    global _memory_resolver_service_instance
    if _memory_resolver_service_instance is None:
        _memory_resolver_service_instance = MemoryResolverService()

    return _memory_resolver_service_instance
