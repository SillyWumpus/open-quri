"""Bedrock の埋め込み（BedrockEmbedder）のテスト"""

from typing import Any

from botocore.awsrequest import AWSResponse

from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL, BedrockEmbedder
from tests.fake_bedrock import fake_bedrock_client, json_response


class RecordingBedrock:
    """リクエストを記録し、本文の文字数を先頭の値にした埋め込みを返す"""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, path: str, body: dict[str, Any]) -> AWSResponse:
        self.requests.append((path, body))
        return json_response(
            {"embedding": [float(len(body["inputText"])), 0.5], "inputTextTokenCount": 1}
        )


class TestBedrockEmbedder:
    async def test_質問をモデルと次元数を指定して埋め込む(self) -> None:
        api = RecordingBedrock()

        vector = await BedrockEmbedder(fake_bedrock_client(api)).embed("検索とは")

        assert vector == [4.0, 0.5]
        assert api.requests == [
            (
                "/model/amazon.titan-embed-text-v2:0/invoke",
                {"inputText": "検索とは", "dimensions": 512, "normalize": True},
            )
        ]

    async def test_複数のテキストは1件ずつ送り入力順に返す(self) -> None:
        api = RecordingBedrock()
        texts = ["あ" * n for n in range(1, 21)]

        vectors = await BedrockEmbedder(fake_bedrock_client(api)).embed_batch(texts)

        assert [v[0] for v in vectors] == [float(n) for n in range(1, 21)]
        assert sorted(body["inputText"] for _, body in api.requests) == texts

    def test_埋め込みの種類はTitanの512次元である(self) -> None:
        embedder = BedrockEmbedder(fake_bedrock_client(RecordingBedrock()))

        assert embedder.model == BEDROCK_EMBEDDING_MODEL
        assert (embedder.model.name, embedder.model.dimensions) == (
            "amazon.titan-embed-text-v2:0",
            512,
        )
