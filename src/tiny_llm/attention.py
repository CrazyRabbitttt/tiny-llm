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
        期望输入的shape:
            query: (B, L, D)
            key: (B, L, D)
            value: (B, L, D)
        期望输出的shape:
            (B, L, D)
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
        hidden_size: int, # header * head_dim
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        """
        B: batch = 10
        L: sequence length = 11
        D: header dimension = 3 
        H: num heads = 9

        query shape: (B, L, H * D)
        wq shape: (H * D, H * D)
        mask shape: (L, L)

        1. 首先进行线性变换, 生成 Q K V --> linear(query, wq) --> shape (B, L, H * D)
        2. 需要进行reshape和transpose, 将最后一个维度拆分成多个heads --> shape (B, H, L, D)
        3. attention
        4. 线性变换 --> shape (B, L, H * D)
        4. 线性变换, 生成最终的输出 --> linear(output, wo)

        """

        B = query.shape[0]
        L = query.shape[1]
        H = self.num_heads
        D = self.head_dim

        # 线性转换, 计算 Q K V
        q = linear(query, self.wq)
        k = linear(key, self.wk)
        v = linear(value, self.wv)

        # print(f"debug q.shape: {q.shape}")
        # print(f"debug B: {B}, L: {L}, H: {H}, D: {D}")

        # 进行reshape和transpose, 将header对应的维度提前
        q = q.reshape(B, L, H, D)
        k = k.reshape(B, L, H, D)
        v = v.reshape(B, L, H, D)
        # print(f"debug q1.shape: {q.shape}")
        

        # transpose, 将header对应的维度提前
        q = q.transpose(0, 2, 1, 3)
        print(f"debug q1.shape: {q.shape}")
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        
        # attention
        output = scaled_dot_product_attention_simple(q, k, v, mask=mask)
        print(f"debug output.shape: {output.shape}")

        # concat output, shape from (B, H, L, D) to (B, L, H * D)
        output = output.transpose(0, 2, 1, 3)
        output = output.reshape(B, L, H * D)

        return linear(output, self.wo)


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
