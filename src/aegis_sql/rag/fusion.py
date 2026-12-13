"""多路召回结果的融合：RRF（Reciprocal Rank Fusion）。

RRF = 把每一路的名次取倒数相加（1/(k+rank)），k 默认 60。
它不依赖分数尺度，所以 BM25 的分数和向量相似度可以直接混在一起排。
"""

from __future__ import annotations


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60, top_k: int | None = None) -> list[tuple[str, float]]:
    """把多路 “有序名字列表” 融合成一个排序。
    输入: ranked_lists（如 [[表A, 表B], [表B, 表C]]）, k（平滑常数）, top_k
    输出: [(名字, 融合分数)]，降序
    步骤:
      ├─ 1. 逐路遍历，第 rank 名贡献 1/(k+rank)
      ├─ 2. 同名累加
      └─ 3. 按总分降序，必要时截断
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, name in enumerate(ranked, start=1):
            scores[name] = scores.get(name, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if top_k is None:
        return ordered
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    return ordered[:top_k]
