import pytest

from app_core.comparison import run_evaluation
from app_core.dataset import load_sample_dataset
from app_core.llm import LLMClient, LLMConfig
from app_core.templates import DEFAULT_TEMPLATES


@pytest.fixture
def mock_client():
    return LLMClient(LLMConfig(mock_mode=True))


@pytest.fixture(scope="session")
def sample_results():
    client = LLMClient(LLMConfig(mock_mode=True))
    return run_evaluation(DEFAULT_TEMPLATES, load_sample_dataset(), client)
