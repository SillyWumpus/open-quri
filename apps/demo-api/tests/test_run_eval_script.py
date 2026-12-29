"""評価の実行（scripts/run_eval.py）のテスト

サーバの代わりに httpx の MockTransport で SSE を返し、トレースのファイルは直接書く。
"""

import csv
import json
from pathlib import Path

import httpx
import pytest

from scripts.run_eval import Question, load_questions, run_eval, summarize, write_judgement_sheet

_QUESTION = Question(no="1", text="検索とは？")


def _sse(*events: dict) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)
    return httpx.Response(200, text=body + "data: [DONE]\n\n")


def _answered(thread_id: str) -> httpx.Response:
    return _sse(
        {"type": "start", "messageId": "m"},
        {"type": "data-thread", "data": {"threadId": thread_id, "requestToken": "r"}},
        {"type": "text-delta", "id": "t", "delta": "回答"},
        {"type": "text-delta", "id": "t", "delta": "です。"},
        {"type": "finish", "reason": "stop"},
    )


def _failed(thread_id: str) -> httpx.Response:
    return _sse(
        {"type": "data-thread", "data": {"threadId": thread_id, "requestToken": "r"}},
        {"type": "error", "errorCode": "generation_failed", "errorText": "x"},
        {"type": "finish", "reason": "error"},
    )


def _client(responses: list[httpx.Response]) -> httpx.Client:
    return httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(lambda _request: responses.pop(0))
    )


def _write_trace(path: Path, thread_id: str) -> None:
    trace = {
        "thread_id": thread_id,
        "versions": {"model": "nova"},
        "tool_calls": [{"name": "vector_search"}, {"name": "keyword_search"}],
        "citations": [{"title": "資料"}],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    path.write_text(json.dumps(trace) + "\n", encoding="utf-8")


class TestRunEval:
    def test_回答とトレースのトークン数と検索回数を質問ごとに記録する(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "traces.jsonl"
        _write_trace(trace_file, "thread-1")

        (row,) = run_eval(
            _client([_answered("thread-1")]), [_QUESTION], runs=1, trace_file=trace_file
        )

        assert (row["no"], row["run"], row["error"]) == ("1", 1, None)
        assert row["answer"] == "回答です。"
        assert (row["input_tokens"], row["output_tokens"], row["searches"]) == (100, 20, 2)
        assert 0 <= row["first_text_s"] <= row["elapsed_s"]

    def test_回答を生成できなかった質問もエラーとして残す(self, tmp_path: Path) -> None:
        (row,) = run_eval(
            _client([_failed("t")]), [_QUESTION], runs=1, trace_file=tmp_path / "none.jsonl"
        )

        assert row["error"] == "generation_failed"
        assert row["input_tokens"] is None

    def test_途中で通信に失敗しても残りの質問を続ける(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if json.loads(request.content)["message"] == _QUESTION.text:
                raise httpx.ReadTimeout("timeout")
            return _failed("t")

        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
        questions = [_QUESTION, Question(no="2", text="埋め込みとは？")]

        rows = run_eval(client, questions, runs=1, trace_file=tmp_path / "none.jsonl")

        assert [row["error"] for row in rows] == ["ReadTimeout", "generation_failed"]

    def test_全問を1周してから次の周に進む(self, tmp_path: Path) -> None:
        questions = [_QUESTION, Question(no="2", text="埋め込みとは？")]

        rows = run_eval(
            _client([_failed("t") for _ in range(4)]),
            questions,
            runs=2,
            trace_file=tmp_path / "none.jsonl",
        )

        assert [(r["run"], r["no"]) for r in rows] == [(1, "1"), (1, "2"), (2, "1"), (2, "2")]


class TestSummarize:
    def test_失敗を除いた平均と95パーセンタイルを出す(self) -> None:
        ok = [
            {
                "error": None,
                "first_text_s": 1.0,
                "elapsed_s": float(n),
                "input_tokens": n * 10,
                "output_tokens": n,
                "searches": 1,
            }
            for n in range(1, 21)
        ]

        summary = summarize([*ok, {"error": "generation_failed"}])

        assert (summary["answered"], summary["failed"]) == (20, 1)
        assert summary["elapsed_s"] == {"mean": 10.5, "p95": 19.0}
        assert summary["input_tokens"] == {"mean": 105.0, "p95": 190}


class TestFiles:
    def test_BOMつきのCSVから質問を読む(self, tmp_path: Path) -> None:
        path = tmp_path / "questions.csv"
        path.write_text("no,question\n1,検索とは？\n", encoding="utf-8-sig")

        assert load_questions(path) == [_QUESTION]

    def test_質問の列がなければ必要な列を示して失敗する(self, tmp_path: Path) -> None:
        path = tmp_path / "questions.csv"
        path.write_text("番号,質問\n1,検索とは？\n", encoding="utf-8")

        with pytest.raises(ValueError, match="no, question"):
            load_questions(path)

    def test_判定用のCSVに回答と空の判定欄を書く(self, tmp_path: Path) -> None:
        path = tmp_path / "judge.csv"

        write_judgement_sheet(
            path,
            [{"no": "1", "run": 1, "question": "検索とは？", "answer": "回答", "error": None}],
        )

        with path.open(encoding="utf-8-sig", newline="") as f:
            (row,) = csv.DictReader(f)
        assert row == {
            "no": "1",
            "run": "1",
            "question": "検索とは？",
            "answer": "回答",
            "error": "",
            "判定": "",
            "失敗分類": "",
        }
