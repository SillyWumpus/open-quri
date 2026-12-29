"""Bedrock の接続確認（scripts/check_bedrock.py）のテスト"""

from typing import Any

import pytest
from botocore.awsrequest import AWSResponse

from scripts.check_bedrock import check_bedrock
from tests.fake_bedrock import fake_bedrock_client, json_response, stream_response

_MODEL_NAME = "amazon.nova-lite-v1:0"


def _nova_turn() -> AWSResponse:
    return stream_response(
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "<thinking>"}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": " 検索する"}}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t", "name": "search"}}},
        ),
        ("messageStop", {"stopReason": "tool_use"}),
    )


class TestCheckBedrock:
    def test_応答の断片とツール呼び出しと埋め込みの次元数を表示する(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def handler(path: str, _body: dict[str, Any]) -> AWSResponse:
            if path.endswith("/converse-stream"):
                return _nova_turn()
            return json_response({"embedding": [0.1] * 512, "inputTextTokenCount": 1})

        assert check_bedrock(fake_bedrock_client(handler), _MODEL_NAME) == 0

        out = capsys.readouterr().out
        assert "['<thinking>', ' 検索する']" in out
        assert "ツール呼び出し: search" in out
        assert "512 次元" in out

    def test_モデルを使えなくても埋め込みまで確かめて失敗を返す(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def handler(path: str, _body: dict[str, Any]) -> AWSResponse:
            if path.endswith("/converse-stream"):
                return json_response({"message": "no"}, status=403, error="AccessDeniedException")
            return json_response({"embedding": [0.1] * 512, "inputTextTokenCount": 1})

        assert check_bedrock(fake_bedrock_client(handler), _MODEL_NAME) == 1

        out = capsys.readouterr().out
        assert "AccessDeniedException" in out
        assert "512 次元" in out
