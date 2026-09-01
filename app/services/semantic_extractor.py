# semantic_extractor.py
# Semantic memory extraction


from openai import OpenAI

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.semantic import MemoryExtractionResult

logger = get_logger(__name__)
curr_prompt_ver = "semantic_v2"


class SemnaticExtractor:
    """Service responsible for extracting atomic semantic memories from conversation turns."""

    def __init__(
        self, settings: Settings | None = None, client: OpenAI | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or OpenAI(api_key=self.settings.OPENAI_API_KEY)
        self.system_prompt = self.settings.load_prompt(prompt_ver=curr_prompt_ver)

    def extract_semantic_memory(
        self, user_msg: str, assistant_msg: str
    ) -> MemoryExtractionResult:
        """Parses a dialogue turn and extracts structured atomic facts"""
        logger.info("Starting semantic memory extraction...")
        turn_payload = f"User: {user_msg}\nAssistant: {assistant_msg}"

        try:
            response = self.client.beta.chat.completions.parse(
                model=self.settings.EXTRACTION_MODEL,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": turn_payload},
                ],
                response_format=MemoryExtractionResult,
            )

            res = response.choices[0].message.parsed

            if res and res.facts:
                logger.info("Successfully extracted %d facts...", len(res.facts))
                return res

            logger.info("No durable facts extracted from this turn.")
            return MemoryExtractionResult(facts=[])

        except Exception as e:
            logger.error(
                "Failed to extract semantic memories: %s", str(e), exc_info=True
            )
            raise


# Private module var to hold a single shared instance
_semantic_extractor_service: SemnaticExtractor | None = None


def get_semnatic_extractor_service() -> SemnaticExtractor:
    """Helper factory for instantiating the service"""
    global _semantic_extractor_service
    if _semantic_extractor_service is None:
        _semantic_extractor_service = SemnaticExtractor()

    return _semantic_extractor_service
