"""
模型定义模块
- 3 层 MLP：Input(784) -> Hidden1 -> Hidden2 -> Output(10)
- 支持 ReLU / Sigmoid / Tanh 激活函数，可自由切换
- 不采用深度学习框架手动计算导数
- He / Xavier 权重初始化
"""

import numpy as np

# 定义激活函数及其导数
# 1.relu
def relu_forward(z: np.ndarray) -> np.ndarray:
    return np.maximum(0, z)

def relu_backward(z: np.ndarray) -> np.ndarray:
    return (z > 0).astype(np.float64)

# 2.sigmoid
def sigmoid_forward(z: np.ndarray) -> np.ndarray:
    # 防止溢出
    z_clip = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clip))

def sigmoid_backward(z: np.ndarray) -> np.ndarray:
    s = sigmoid_forward(z)
    return s * (1.0 - s)

# 3.tanh
def tanh_forward(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)

def tanh_backward(z: np.ndarray) -> np.ndarray:
    # dtanh/dz = 1 - tanh²(z)
    t = np.tanh(z)
    return 1.0 - t ** 2

# 激活函数前向及导数字典
ACTIVATIONS = {
    "relu":    (relu_forward,    relu_backward),
    "sigmoid": (sigmoid_forward, sigmoid_backward),
    "tanh":    (tanh_forward,    tanh_backward),
}


# Softmax 输出层
def softmax(z: np.ndarray) -> np.ndarray:
    z_shifted = z - np.max(z, axis=1, keepdims=True)  # 防止溢出
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class MLP:
    """
    三层全连接神经网络
    Input(784) -> Hidden1(h1) -> Hidden2(h2) -> Output(10)

    - input_dim  : 输入维度，Fashion-MNIST = 784
    - hidden1    : 第一隐藏层神经元数
    - hidden2    : 第二隐藏层神经元数
    - output_dim : 输出类别数，Fashion-MNIST = 10
    - activation : 激活函数名称，"relu" | "sigmoid" | "tanh"
    - seed       : 随机种子用于权重初始化
    """

    def __init__(self, input_dim: int = 784, hidden1: int = 256,
                 hidden2: int = 128, output_dim: int = 10,
                 activation: str = "relu", seed: int = 42):
        assert activation in ACTIVATIONS, \
            f"不支持的激活函数 '{activation}'，可选: {list(ACTIVATIONS.keys())}"

        self.activation_name = activation
        self.act_fn, self.act_deriv = ACTIVATIONS[activation]

        rng = np.random.default_rng(seed)

        # 权重初始化
        # ReLU - He 初始化:  std = sqrt(2 / fan_in)
        # Sigmoid/Tanh - Xavier 初始化: std = sqrt(2 / (fan_in + fan_out))
        if activation == "relu":
            std1 = np.sqrt(2.0 / input_dim)
            std2 = np.sqrt(2.0 / hidden1)
            std3 = np.sqrt(2.0 / hidden2)
        else:
            std1 = np.sqrt(2.0 / (input_dim + hidden1))
            std2 = np.sqrt(2.0 / (hidden1 + hidden2))
            std3 = np.sqrt(2.0 / (hidden2 + output_dim))

        # W1: (input_dim, hidden1),  b1: (1, hidden1)
        self.W1 = rng.normal(0, std1, (input_dim, hidden1))
        self.b1 = np.zeros((1, hidden1))

        # W2: (hidden1, hidden2),  b2: (1, hidden2)
        self.W2 = rng.normal(0, std2, (hidden1, hidden2))
        self.b2 = np.zeros((1, hidden2))

        # W3: (hidden2, output_dim),  b3: (1, output_dim)
        self.W3 = rng.normal(0, std3, (hidden2, output_dim))
        self.b3 = np.zeros((1, output_dim))

        self.cache = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        前向传播
        """
        z1 = X @ self.W1 + self.b1          # 线性变换 1
        a1 = self.act_fn(z1)                # 激活 1
        z2 = a1 @ self.W2 + self.b2         # 线性变换 2
        a2 = self.act_fn(z2)                # 激活 2
        z3 = a2 @ self.W3 + self.b3         # 线性变换 3
        probs = softmax(z3)                 # softmax 输出概率

        self.cache = {
            "X": X, "z1": z1, "a1": a1,
            "z2": z2, "a2": a2, "z3": z3, "probs": probs,
        }
        return probs

    def get_params(self) -> dict:
        """记录参数"""
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }

    def set_params(self, params: dict):
        """加载参数"""
        self.W1 = params["W1"]
        self.b1 = params["b1"]
        self.W2 = params["W2"]
        self.b2 = params["b2"]
        self.W3 = params["W3"]
        self.b3 = params["b3"]

    def save(self, path: str):
        """将模型参数保存到 .npz 文件"""
        # 保存权重参数
        params = self.get_params()
        # 添加模型结构元数据
        params.update({
            "hidden1": self.W1.shape[1],      # 第一隐藏层大小
            "hidden2": self.W2.shape[1],      # 第二隐藏层大小
            "input_dim": self.W1.shape[0],    # 输入维度 (784)
            "output_dim": self.W3.shape[1],   # 输出维度 (10)
            "activation": self.activation_name, # 激活函数
        })
        np.savez(path, **params)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """从 .npz 文件加载模型参数"""
        data = np.load(path)
        self.set_params({k: data[k] for k in data.files})
        print(f"Model loaded from {path}")
