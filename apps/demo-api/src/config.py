"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う
LlmProviderName = Literal["openai", "gemini", "bedrock"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    # Bedrock を呼ぶリージョン。認証情報は boto3 の標準の探し方（環境変数・~/.aws）に任せる
    aws_region: str = ""
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_provider_setting(self) -> str:
        """LLM_PROVIDER の接続に必須の設定を返す（API キー。Bedrock ならリージョン）。

        Raises:
            RuntimeError: その設定が未設定の場合（設定方法を案内する）
        """
        match self.llm_provider:
            case "openai":
                value, env_name, example = (
                    self.openai_api_key,
                    "OPENAI_API_KEY",
                    "<your-openai-api-key>",
                )
            case "gemini":
                value, env_name, example = (
                    self.gemini_api_key,
                    "GEMINI_API_KEY",
                    "<your-gemini-api-key>",
                )
            case "bedrock":
                value, env_name, example = self.aws_region, "AWS_REGION", "us-east-1"
        if not value:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={self.llm_provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}={example}"
            )
        return value
