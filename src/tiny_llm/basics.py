import mlx.core as mx
import math


def softmax(x: mx.array, axis: int) -> mx.array:
    """
        input: shape(10, 10)的一个矩阵
        output: shape(10, 10)的一个矩阵, 不过对于每一行来说, 所有数据相加的和为 1.0


        对于一个一维度数组的每一个元素计算归一化概率的参考公式:
            e ^ (x - max_x)
        ---------------
           sum(e ^ (x - max_x))

        实际上因为e ^ x可能会直接overflow, 所以这里会减去 max
    """

    # 获取每一行的最大值 --> shape(10,1)
    max_val = mx.max(x, axis=axis, keepdims=True)

    # 获取每一个元素的e^(x-max) --> shape(10, 10)
    exp_val = mx.exp(x - max_val)

    # 获取每一行的和 --> shape(10, 1)
    sum_val = mx.sum(exp_val, axis=axis, keepdims=True)

    return exp_val / sum_val


def linear(
    x: mx.array,
    w: mx.array,
    bias: mx.array | None = None,
) -> mx.array:
    """
        线性变换层:
        y = x @ w ^T + bias
    """
    y = x @ w.T
    if bias is not None:
        y = y + bias
    return y


def silu(x: mx.array) -> mx.array:
    pass
