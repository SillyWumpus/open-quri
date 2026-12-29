"""Bedrock を使えるかの確認: チャットのモデルと埋め込みのモデルを 1 回ずつ呼ぶ

教材も索引も使わない。使い方（apps/demo-api から。AWS の認証情報を環境変数か ~/.aws に用意しておく）:

    AWS_REGION=us-east-1 uv run python scripts/check_bedrock.py --model amazon.nova-lite-v1:0

ツールを渡したときの応答の断片をそのまま表示する。Nova は、ツールを使うときに <thinking> で
囲んだ考えを回答の文に混ぜることがあり、その分かれ方を見て扱いを決めるため。
"""

import argparse
import sys
from pathlib import Path

import boto3
from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.embeddings import BedrockEmbedder  # noqa: E402

_SEARCH_TOOL = {
    "toolSpec": {
        "name": "search",
        "description": "Search course materials.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            }
        },
    }
}


def _check_chat(client: BaseClient, model_name: str) -> None:
    response = client.converse_stream(
        modelId=model_name,
        messages=[{"role": "user", "content": [{"text": "検索ツールで「RAG」を調べてください。"}]}],
        toolConfig={"tools": [_SEARCH_TOOL]},
    )
    texts: list[str] = []
    tools: list[str] = []
    for event in response["stream"]:
        if text := event.get("contentBlockDelta", {}).get("delta", {}).get("text"):
            texts.append(text)
        if tool := event.get("contentBlockStart", {}).get("start", {}).get("toolUse"):
            tools.append(tool["name"])
    print(f"チャット（{model_name}）: 成功")
    print(f"  応答の断片: {texts}")
    print(f"  ツール呼び出し: {', '.join(tools) or 'なし'}")


def _check_embedding(client: BaseClient) -> None:
    vector = BedrockEmbedder(client).embed_sync("RAG とは")
    print(f"埋め込み（{BedrockEmbedder.model.name}）: 成功（{len(vector)} 次元）")


def check_bedrock(client: BaseClient, model_name: str) -> int:
    """チャットと埋め込みを 1 回ずつ呼んで結果を表示する。どちらかが失敗したら 1 を返す"""
    exit_code = 0
    checks = (
        ("チャット", lambda: _check_chat(client, model_name)),
        ("埋め込み", lambda: _check_embedding(client)),
    )
    for label, check in checks:
        try:
            check()
        except (BotoCoreError, ClientError) as e:
            print(f"{label}: 失敗\n  {e}")
            exit_code = 1
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bedrock のモデルを使えるかを確かめる")
    parser.add_argument("--model", default="amazon.nova-lite-v1:0", help="チャットのモデル")
    args = parser.parse_args(argv)

    region = AgentSettings().aws_region
    if not region:
        print("AWS_REGION が設定されていません（例: AWS_REGION=us-east-1）")
        return 1
    print(f"リージョン: {region}")
    return check_bedrock(boto3.client("bedrock-runtime", region_name=region), args.model)


if __name__ == "__main__":
    raise SystemExit(main())
