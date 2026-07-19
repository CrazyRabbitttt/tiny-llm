import mlx.core as mx
from .basics import softmax, linear


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    """
        实现一个简单版本的 attention
    """
    # 计算scale --> 1.0 / sqrt(D)
    if scale is None:
        scale = 1.0 / (key.shape[-1] ** 0.5)

    # key的最后两个维度进行转置(无论输入的张量的shape是多少)
    key = key.swapaxes(-1, -2)

    # 计算 Q 和 K的点积相似度 --> 最后两个维度的shape(L, L)
    q_k_sim = query @ key * scale

    # 补充掩码
    if mask is not None:
        q_k_sim = q_k_sim + mask
    
    # 进行 softmax归一化
    q_k_sim = softmax(q_k_sim, axis=-1)

    # qk的相似度点积v --> 最后两个维度的shape(L, D)
    return q_k_sim @ value


class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        pass

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        pass


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    pass


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    pass


def flash_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    pass
