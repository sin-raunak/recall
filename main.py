# main.py
# Full pipeline for semantic memory insertion

from app.core.logging import get_logger, setup_logging
from app.services.semantic_extractor import get_semnatic_extractor_service
from app.services.vector_store import get_vector_store_service

setup_logging()
logger = get_logger(__name__)


def main():

    # Local testing data
    user_id = "723fd92a-d9ac-4214-905c-26dd6799b4eb"
    session_id = "8743c24a-4296-427d-a0a7-a4e2249dcf16"
    user_msg = "Can you provide images & links with the response"
    assistant_msg = (
        "That is a great choice, having images & links will help! Sure here they are!"
    )

    # Initiate services
    semantic_extractor_svc = get_semnatic_extractor_service()
    vector_store_svc = get_vector_store_service()

    # Extract facts
    extracted_facts = semantic_extractor_svc.extract_semantic_memory(
        user_msg=user_msg, assistant_msg=assistant_msg
    )


if __name__ == "__main__":
    main()
