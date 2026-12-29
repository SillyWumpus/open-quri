"""Bedrock Runtime の代わり

boto3 のクライアントはそのまま使い、HTTP を送る直前（before-send）で用意した応答を返す。
リクエストの組み立てと応答の解釈は本物の SDK が行う。
"""

import json
import struct
import zlib
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

import boto3
from botocore.awsrequest import AWSResponse
from botocore.client import BaseClient

REGION = "us-east-1"


class _Raw:
    """botocore が読む urllib3 応答の代わり"""

    def __init__(self, body: bytes):
        self._body = body

    def stream(self, *_args: Any, **_kwargs: Any):
        yield self._body

    def read(self, *_args: Any, **_kwargs: Any) -> bytes:
        body, self._body = self._body, b""
        return body

    def close(self) -> None:
        pass


def json_response(body: dict[str, Any], status: int = 200, error: str = "") -> AWSResponse:
    headers = {"content-type": "application/json"}
    if error:
        headers["x-amzn-errortype"] = error
    return AWSResponse("", status, headers, _Raw(json.dumps(body).encode()))


def _event_header(name: str, value: str) -> bytes:
    return (
        bytes([len(name)])
        + name.encode()
        + b"\x07"
        + struct.pack("!H", len(value))
        + value.encode()
    )


def _event(event_type: str, payload: dict[str, Any]) -> bytes:
    """AWS の event stream 形式の 1 メッセージ"""
    headers = (
        _event_header(":message-type", "event")
        + _event_header(":event-type", event_type)
        + _event_header(":content-type", "application/json")
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack("!I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack("!I", zlib.crc32(message))


def stream_response(*events: tuple[str, dict[str, Any]]) -> AWSResponse:
    """ConverseStream の応答"""
    body = b"".join(_event(name, payload) for name, payload in events)
    return AWSResponse("", 200, {"content-type": "application/vnd.amazon.eventstream"}, _Raw(body))


def fake_bedrock_client(handler: Callable[[str, dict[str, Any]], AWSResponse]) -> BaseClient:
    """handler に API のパスと JSON 本文を渡し、返った応答を使うクライアントを作る"""
    client = boto3.client(
        "bedrock-runtime",
        region_name=REGION,
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
    )

    def before_send(request: Any, **_kwargs: Any) -> AWSResponse:
        path = unquote(request.url.split(".amazonaws.com", 1)[1])
        return handler(path, json.loads(request.body))

    client.meta.events.register("before-send.bedrock-runtime", before_send)
    return client
