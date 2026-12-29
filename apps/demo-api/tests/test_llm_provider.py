"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立てのテスト"""

import pytest
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings
from src.infrastructure.embeddings import BedrockEmbedder, GeminiEmbedder, OpenAIEmbedder
from src.infrastructure.llm_provider import create_llm_provider


class TestCreateLlmProvider:
    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="gemini", gemini_api_key="gemini-fake")
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)

    def test_BedrockではNovaのチャットモデルとTitanの埋め込みを使う(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        provider = create_llm_provider(
            AgentSettings(llm_provider="bedrock", aws_region="us-west-2")
        )

        model = provider.create_chat_model("amazon.nova-micro-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "amazon.nova-micro-v1:0"
        assert model.client.meta.region_name == "us-west-2"
        assert isinstance(provider.create_embedder(), BedrockEmbedder)
