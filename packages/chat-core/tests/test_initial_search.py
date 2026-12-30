"""モデルを呼ぶ前にアプリが行う最初の検索（initial_retriever）のテスト"""

from collections.abc import AsyncIterator

from pydantic_ai.messages import ModelMessage, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from quri_chat_core.application.chat_engine_event import (
    TextDelta,
    ToolCallStarted,
    ToolInputAvailable,
    ToolOutputAvailable,
)
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.infrastructure.trace_record import TraceRecord
from tests.test_retriever import _FakeRetriever, _make_block

_SCOPE = ResolvedScope(
    course_slug="ml-course",
    course_name="機械学習",
    lecture_slug="nn-lecture",
    lecture_name="ニューラルネットワーク",
)


class _AnsweringModel:
    """検索のツールは呼ばず、渡された block_id を根拠に申告してから答えるモデル"""

    def __init__(self, used: list[RetrievedBlock]):
        self._used = used
        self.requests: list[list[ModelMessage]] = []

    async def stream(
        self,
        messages: list[ModelMessage],
        info: AgentInfo,  # noqa: ARG002 -- FunctionModel の呼び出しの形
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        self.requests.append(list(messages))
        if len(self.requests) == 1:
            ids = ", ".join(f'"{b.block_id}"' for b in self._used)
            yield {
                0: DeltaToolCall(
                    name="record_answer_basis",
                    json_args=f'{{"answer_type": "grounded", "used_block_ids": [{ids}]}}',
                )
            }
        else:
            yield "回答です。"


async def _run(
    retriever: _FakeRetriever, model: _AnsweringModel, records: list[TraceRecord]
) -> list[object]:
    engine = PydanticAIChatEngine(
        model=FunctionModel(stream_function=model.stream),
        initial_retriever=retriever,
        trace_sink=records.append,
    )
    return [e async for e in engine.stream_response("質問", (), resolved_scope=_SCOPE)]


class TestInitialSearch:
    async def test_モデルが検索しなくても質問で検索した教材を渡し出典を付ける(self) -> None:
        block = _make_block()
        retriever, model = _FakeRetriever(blocks=[block]), _AnsweringModel([block])

        events = await _run(retriever, model, [])

        assert retriever.calls == [("質問", "ml-course", "nn-lecture")]
        parts = [part for message in model.requests[0] for part in message.parts]
        assert [p.content for p in parts if isinstance(p, UserPromptPart)] == ["質問"]
        (returned,) = [p for p in parts if isinstance(p, ToolReturnPart)]
        assert block.content in str(returned.content)
        assert [e.title for e in events if isinstance(e, SourceDocument)] == [block.title]

    async def test_最初の検索も画面のツールの動きとトレースに出す(self) -> None:
        block = _make_block()
        records: list[TraceRecord] = []

        events = await _run(_FakeRetriever(blocks=[block]), _AnsweringModel([block]), records)

        tool_events = [
            e
            for e in events
            if isinstance(e, ToolCallStarted | ToolInputAvailable | ToolOutputAvailable)
        ]
        assert [type(e) for e in tool_events] == [
            ToolCallStarted,
            ToolInputAvailable,
            ToolOutputAvailable,
        ]
        assert len({e.tool_call_id for e in tool_events}) == 1
        (call,) = records[0].tool_calls
        assert (call.name, dict(call.args)) == ("vector_search", {"query": "質問"})
        assert [r.block_id for r in call.results] == [block.block_id]

    async def test_最初の検索が失敗してもエラーをモデルに伝えて回答する(self) -> None:
        model = _AnsweringModel([])

        events = await _run(_FakeRetriever(error=RuntimeError("broken")), model, [])

        (returned,) = [
            p for m in model.requests[0] for p in m.parts if isinstance(p, ToolReturnPart)
        ]
        assert returned.content == "（教材検索でエラーが発生しました）"
        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == "回答です。"
