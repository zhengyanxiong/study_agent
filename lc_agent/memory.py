"""长期记忆：和原生版保持同一套语义，方便两版对比。

检索逻辑故意没改：按空格切词、按命中数排序、按 user_id 过滤，
score 为 0 也照常返回。中文场景下这套检索是坏的，问题留给后面单独修。
"""

from __future__ import annotations

from typing import List, Tuple

from common_data import MemoryItem


class LongTermMemory:
    def __init__(self) -> None:
        self._items: List[MemoryItem] = []

    def add(self, item: MemoryItem) -> None:
        self._items.append(item)

    def search(self, query: str, user_id: str, top_k: int = 3) -> List[MemoryItem]:
        keywords = [word.lower() for word in query.split() if len(word) > 1]
        matched: List[Tuple[int, MemoryItem]] = []
        for item in self._items:
            if item.user_id != user_id:
                continue
            score = sum(1 for keyword in keywords if keyword in item.content.lower())
            matched.append((score, item))
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in matched[:top_k]]
