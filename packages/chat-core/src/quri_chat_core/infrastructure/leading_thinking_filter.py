"""モデルが回答の先頭に書く <thinking>…</thinking> を取り除く

Amazon Nova は、ツールを渡すと考えを専用の形式ではなく回答の文に混ぜて返す。タグは
"<thinking" と ">" のように断片にまたがって届くため、断片ごとの一致では見分けられない。
プロンプトの書き方を説明する回答では <thinking> が本文として出るので、先頭にあるものだけを除く。
"""

_START = "<thinking>"
_END = "</thinking>"


class LeadingThinkingFilter:
    """1 つのテキストのまとまりを断片ごとに受け取り、先頭の考えを除いて返す"""

    def __init__(self) -> None:
        # 先頭が考えかどうか決まるまで、または考えが終わるまで保留している文。決まったあとは None
        self._pending: str | None = ""

    def feed(self, chunk: str) -> str:
        if self._pending is None:
            return chunk
        self._pending += chunk
        if self._pending.startswith(_START):
            _, end, rest = self._pending.partition(_END)
            # 考えと回答の間の改行が次の断片で届くことがあるため、回答の 1 文字目まで待つ
            if not end or not rest.strip():
                return ""
            self._pending = None
            return rest.lstrip()
        if _START.startswith(self._pending):
            return ""
        text, self._pending = self._pending, None
        return text

    def finish(self) -> str:
        """保留している文のうち、考えではなかったものを返す"""
        text, self._pending = self._pending or "", None
        return "" if text.startswith(_START) else text


def strip_leading_thinking(text: str) -> str:
    """全文がそろっている回答から、先頭の考えを除く"""
    thinking_filter = LeadingThinkingFilter()
    return thinking_filter.feed(text) + thinking_filter.finish()
