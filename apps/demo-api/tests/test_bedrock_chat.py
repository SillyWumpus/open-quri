"""LLM_PROVIDER=bedrock でのチャットの通しテスト

create_app が組み立てる本物のチャットエンジンを使い、Bedrock の HTTP だけを差し替える。
"""

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from botocore.awsrequest import AWSResponse
from httpx import ASGITransport, AsyncClient

from src.config import AgentSettings
from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import connect_index
from src.infrastructure.llm_provider import BedrockLlmProvider
from src.main import create_app
from tests.conftest import FakeEmbedder, parse_sse_events
from tests.fake_bedrock import REGION, fake_bedrock_client, json_response, stream_response

_MODEL_NAME = "amazon.nova-lite-v1:0"


def _text_turn(text: str) -> AWSResponse:
    return stream_response(
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": text}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "end_turn"}),
        ("metadata", {"usage": _USAGE, "metrics": {"latencyMs": 1}}),
    )


def _tool_turn(name: str, args: dict[str, Any]) -> AWSResponse:
    return stream_response(
        ("messageStart", {"role": "assistant"}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t1", "name": name}}},
        ),
        (
            "contentBlockDelta",
            {"contentBlockIndex": 0, "delta": {"toolUse": {"input": json.dumps(args)}}},
        ),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "tool_use"}),
        ("metadata", {"usage": _USAGE, "metrics": {"latencyMs": 1}}),
    )


_USAGE = {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}


class FakeBedrock:
    """生成は用意した応答を順に返し、埋め込みはフェイク埋め込みで返す"""

    def __init__(self, turns: list[AWSResponse]):
        self._turns = turns
        self.converse_requests: list[dict[str, Any]] = []

    def __call__(self, path: str, body: dict[str, Any]) -> AWSResponse:
        if path == f"/model/{_MODEL_NAME}/converse-stream":
            self.converse_requests.append(body)
            return self._turns.pop(0)
        if path == f"/model/{BEDROCK_EMBEDDING_MODEL.name}/invoke":
            vector = FakeEmbedder(BEDROCK_EMBEDDING_MODEL)._vector(body["inputText"])
            return json_response({"embedding": vector, "inputTextTokenCount": 1})
        raise AssertionError(f"想定していない API: {path}")


@pytest.fixture
async def bedrock_index_conn(
    materials_dir: Path, tmp_path: Path
) -> AsyncIterator[sqlite3.Connection]:
    path = tmp_path / "bedrock-index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))
    conn = connect_index(path)
    yield conn
    conn.close()


async def _post_chat(
    api: FakeBedrock, index_conn: sqlite3.Connection, tmp_path: Path
) -> list[dict]:
    settings = AgentSettings(
        llm_provider="bedrock",
        aws_region=REGION,
        answer_agent_model_name=_MODEL_NAME,
        chat_db_path=str(tmp_path / "chat.sqlite"),
        materials_dir=str(tmp_path / "materials"),
        quri_trace=False,
    )
    app = create_app(
        settings,
        index_conn=index_conn,
        llm_provider=BedrockLlmProvider(fake_bedrock_client(api)),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as c:
        response = await c.post(
            "/v1/chat",
            json={
                "message": "パーセプトロンとは？",
                "request_token": "550e8400-e29b-41d4-a716-446655440000",
            },
        )
    assert response.status_code == 200
    return parse_sse_events(response.text)


class TestBedrockChat:
    async def test_質問をTitanで埋め込んで教材を検索しNovaの回答が返る(
        self, bedrock_index_conn: sqlite3.Connection, tmp_path: Path
    ) -> None:
        api = FakeBedrock(
            [_tool_turn("vector_search", {"query": "パーセプトロン"}), _text_turn("回答です。")]
        )

        events = await _post_chat(api, bedrock_index_conn, tmp_path)

        assert "".join(e["delta"] for e in events if e.get("type") == "text-delta") == "回答です。"
        assert events[-1] == {"type": "finish", "reason": "stop"}
        # 検索で見つかった教材の本文が、2 回目の生成のときに Nova へ渡る
        assert "パーセプトロンは最も単純なニューラルネットワークである" in json.dumps(
            api.converse_requests[1]["messages"], ensure_ascii=False
        )

    async def test_Novaが検索しなくても質問で検索した教材をNovaに渡す(
        self, bedrock_index_conn: sqlite3.Connection, tmp_path: Path
    ) -> None:
        api = FakeBedrock([_text_turn("回答です。")])

        await _post_chat(api, bedrock_index_conn, tmp_path)

        assert "パーセプトロンは最も単純なニューラルネットワークである" in json.dumps(
            api.converse_requests[0]["messages"], ensure_ascii=False
        )

    async def test_モデルの利用を拒否されると応答を生成できなかったエラーになる(
        self, bedrock_index_conn: sqlite3.Connection, tmp_path: Path
    ) -> None:
        denied = json_response({"message": "denied"}, status=403, error="AccessDeniedException")

        events = await _post_chat(FakeBedrock([denied]), bedrock_index_conn, tmp_path)

        error = next(e for e in events if e.get("type") == "error")
        assert error["errorCode"] == "generation_failed"
