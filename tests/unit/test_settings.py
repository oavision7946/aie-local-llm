from collections.abc import Iterator

import pytest

from app.core.config import clear_config_cache
from app.core.settings import EmbeddingsConfig, RagConfig, get_settings, reset_settings


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    reset_settings()
    yield
    reset_settings()


def test_loads_real_config_files() -> None:
    settings = get_settings()
    assert settings.engines.active == "vllm"
    assert any(e.name == "vllm" for e in settings.engines.engines)
    assert settings.rag.chunking.chunk_size > settings.rag.chunking.chunk_overlap


def test_active_engine_resolves() -> None:
    settings = get_settings()
    engine = settings.engines.active_engine()
    assert engine.name == settings.engines.active


def _rag_config(*embeddings: EmbeddingsConfig) -> RagConfig:
    settings = get_settings()
    return RagConfig(
        embeddings=list(embeddings),
        chunking=settings.rag.chunking,
        retrieval=settings.rag.retrieval,
    )


def test_active_embeddings_resolves_the_one_enabled_entry() -> None:
    enabled = EmbeddingsConfig(model="enabled-model", enabled=True)
    disabled = EmbeddingsConfig(model="disabled-model", enabled=False)
    rag = _rag_config(disabled, enabled)
    assert rag.active_embeddings().model == "enabled-model"


def test_active_embeddings_raises_when_none_enabled() -> None:
    rag = _rag_config(EmbeddingsConfig(model="disabled-model", enabled=False))
    with pytest.raises(ValueError, match="found 0"):
        rag.active_embeddings()


def test_active_embeddings_raises_when_multiple_enabled() -> None:
    rag = _rag_config(
        EmbeddingsConfig(model="a", enabled=True), EmbeddingsConfig(model="b", enabled=True)
    )
    with pytest.raises(ValueError, match="found 2"):
        rag.active_embeddings()


def test_get_settings_is_cached() -> None:
    clear_config_cache()
    first = get_settings()
    second = get_settings()
    assert first is second
