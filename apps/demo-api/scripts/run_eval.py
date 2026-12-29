"""評価用の質問を、起動中の demo-api に複数回ずつ送って計測する CLI

同じ質問でも検索回数やトークン数は毎回ぶれるため、全問を --runs 周して平均と 95 パーセンタイルで比べる。
使い方（apps/demo-api から。サーバは QURI_TRACE=1 で起動しておく）:

    uv run --extra dev python scripts/run_eval.py --questions data/eval/questions.csv \\
        --runs 3 --output data/eval/baseline

questions.csv には no と question の列を用意する。次の 3 つを書き出す。

- <output>.jsonl: 1 回の質問ごとの回答・秒数・トークン数・検索回数
- <output>_judge.csv: 回答を ○・△・× で判定するための表
- <output>_summary.json: 平均と 95 パーセンタイル

回答は教材の内容を含むため、出力は gitignore 済みの data/ に置く。
"""

import argparse
import csv
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

_METRICS = ("first_text_s", "elapsed_s", "input_tokens", "output_tokens", "searches")


@dataclass(frozen=True)
class Question:
    no: str
    text: str


def load_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"no", "question"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} には no, question の列が必要です")
        return [Question(no=row["no"], text=row["question"]) for row in reader]


def _find_trace(trace_file: Path, thread_id: str | None) -> dict[str, Any] | None:
    # 質問ごとに新しいスレッドを作るので、スレッドの ID でトレースが 1 件に決まる
    if thread_id is None or not trace_file.exists():
        return None
    for line in reversed(trace_file.read_text(encoding="utf-8").splitlines()):
        trace = json.loads(line)
        if trace["thread_id"] == thread_id:
            return trace
    return None


def _ask(client: httpx.Client, question: Question, trace_file: Path) -> dict[str, Any]:
    started = time.monotonic()
    first_text_s: float | None = None
    thread_id: str | None = None
    error: str | None = None
    answer: list[str] = []
    body = {"message": question.text, "request_token": str(uuid4())}
    try:
        with client.stream("POST", "/v1/chat", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line.removeprefix("data: "))
                match event["type"]:
                    case "data-thread":
                        thread_id = event["data"]["threadId"]
                    case "text-delta":
                        if first_text_s is None:
                            first_text_s = time.monotonic() - started
                        answer.append(event["delta"])
                    case "error":
                        error = event["errorCode"]
    except httpx.HTTPError as e:
        # 1 問の失敗で、それまでの計測を失わないようにする
        error = type(e).__name__
    elapsed_s = time.monotonic() - started

    trace = _find_trace(trace_file, thread_id)
    return {
        "no": question.no,
        "question": question.text,
        "error": error,
        "answer": "".join(answer),
        "first_text_s": round(first_text_s, 2) if first_text_s is not None else None,
        "elapsed_s": round(elapsed_s, 2),
        "model": trace["versions"]["model"] if trace else None,
        "input_tokens": trace["usage"]["input_tokens"] if trace else None,
        "output_tokens": trace["usage"]["output_tokens"] if trace else None,
        "searches": len(trace["tool_calls"]) if trace else None,
        "citations": [c["title"] for c in trace["citations"]] if trace else [],
    }


def run_eval(
    client: httpx.Client, questions: Sequence[Question], *, runs: int, trace_file: Path
) -> list[dict[str, Any]]:
    """全問を runs 周する。同じ質問を続けて送らず、時間帯による速さの差を質問の間でならす"""
    rows = []
    for run in range(1, runs + 1):
        for question in questions:
            row = {"run": run, **_ask(client, question, trace_file)}
            print(f"[{run}/{runs}] No.{question.no} {row['elapsed_s']}秒 {row['error'] or ''}")
            rows.append(row)
    return rows


def _p95(values: Sequence[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """回答できた分の平均と 95 パーセンタイル。失敗は件数だけ数える"""
    answered = [row for row in rows if row["error"] is None]
    summary: dict[str, Any] = {"answered": len(answered), "failed": len(rows) - len(answered)}
    for metric in _METRICS:
        values = [row[metric] for row in answered if row[metric] is not None]
        if values:
            summary[metric] = {
                "mean": round(sum(values) / len(values), 2),
                "p95": _p95(values),
            }
    return summary


def write_judgement_sheet(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    columns = ["no", "run", "question", "answer", "error"]
    # Excel で文字化けしないよう BOM をつける
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*columns, "判定", "失敗分類"])
        for row in sorted(rows, key=lambda r: (int(r["no"]), r["run"])):
            writer.writerow([*(row[c] for c in columns), "", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="評価用の質問を複数回ずつ送って計測する")
    parser.add_argument("--questions", type=Path, required=True, help="no, question の列を持つ CSV")
    parser.add_argument("--output", type=Path, required=True, help="出力の名前（拡張子なし）")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base-url", default="http://localhost:8001")
    parser.add_argument("--trace-file", type=Path, default=Path("data/traces.jsonl"))
    args = parser.parse_args(argv)

    jsonl = args.output.with_name(f"{args.output.name}.jsonl")
    if jsonl.exists():
        # 判定を書き込んだ前回の結果を、誤って上書きしない
        parser.error(f"出力先がすでにあります: {jsonl}")
    questions = load_questions(args.questions)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(base_url=args.base_url, timeout=120) as client:
        rows = run_eval(client, questions, runs=args.runs, trace_file=args.trace_file)

    jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    write_judgement_sheet(args.output.with_name(f"{args.output.name}_judge.csv"), rows)
    summary = json.dumps(summarize(rows), ensure_ascii=False, indent=2)
    args.output.with_name(f"{args.output.name}_summary.json").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
