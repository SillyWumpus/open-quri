"""回答の先頭に混ざる <thinking> を取り除く処理のテスト"""

import pytest

from quri_chat_core.infrastructure.leading_thinking_filter import (
    LeadingThinkingFilter,
    strip_leading_thinking,
)


def _filter(chunks: list[str]) -> str:
    thinking_filter = LeadingThinkingFilter()
    return "".join([*(thinking_filter.feed(c) for c in chunks), thinking_filter.finish()])


class TestLeadingThinkingFilter:
    def test_Novaの実際の分かれ方で届いたタグと考えを取り除く(self) -> None:
        # 2026-12-30 に us-east-1 の amazon.nova-lite-v1:0 が返した断片の区切り
        chunks = ["<thinking", ">", "User", " has", " asked", ".</", "thinking", ">\n", "RAG", "は"]

        assert _filter(chunks) == "RAGは"

    def test_1つの断片にまとまっていても取り除く(self) -> None:
        assert _filter(["<thinking>考え</thinking>\n\n回答です。"]) == "回答です。"

    @pytest.mark.parametrize(
        "text",
        [
            "回答です。",
            "<thin",
            "<think>とは",
            "Nova は <thinking>考え</thinking> を出します。",
            "",
        ],
    )
    def test_先頭がthinkingタグでなければ文を変えない(self, text: str) -> None:
        assert _filter(list(text)) == text

    def test_タグの可能性がなくなった時点で保留を解いてすぐに流す(self) -> None:
        thinking_filter = LeadingThinkingFilter()

        assert thinking_filter.feed("<t") == ""
        assert thinking_filter.feed("able>") == "<table>"

    def test_閉じないまま終わった考えは出さない(self) -> None:
        assert _filter(["<thinking>", "考えの途中"]) == ""

    def test_全文からも取り除ける(self) -> None:
        assert strip_leading_thinking("<thinking>考え</thinking>\n回答") == "回答"
