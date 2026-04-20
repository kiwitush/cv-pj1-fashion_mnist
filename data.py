"""
数据加载与预处理模块 
- 读取 Fashion-MNIST 数据集
- 归一化到 [0, 1]
- 划分 Train / Validation / Test 集
- 提供 Mini-batch 迭代器
"""

import numpy as np
import os
import gzip
import urllib.request
import struct

# Fashion-MNIST 官方下载地址
_BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}

# 10 个类别名称
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def _download_if_needed(data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    for fname in _FILES.values():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            url = _BASE_URL + fname
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, fpath)
            print(f"  -> saved to {fpath}")


def _read_images(path: str) -> np.ndarray:
    """
    读取 IDX3 格式的图像文件，返回 (N, 784) float64 数组
    """
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols).astype(np.float64)


def _read_labels(path: str) -> np.ndarray:
    """
    读取 IDX1 格式的标签文件，返回 (N,) int 数组
    """
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.astype(np.int64)


def load_fashion_mnist(data_dir: str = "data") -> dict:
    """
    加载 Fashion-MNIST 数据集并返回归一化数据
    """
    _download_if_needed(data_dir)
    train_images = _read_images(os.path.join(data_dir, _FILES["train_images"]))
    train_labels = _read_labels(os.path.join(data_dir, _FILES["train_labels"]))
    test_images  = _read_images(os.path.join(data_dir, _FILES["test_images"]))
    test_labels  = _read_labels(os.path.join(data_dir, _FILES["test_labels"]))

    # 归一化到 [0, 1]
    train_images /= 255.0
    test_images  /= 255.0

    return {
        "train_images": train_images,  # (60000, 784)
        "train_labels": train_labels,  # (60000,)
        "test_images":  test_images,   # (10000, 784)
        "test_labels":  test_labels,   # (10000,)
    }


def train_val_split(images: np.ndarray, labels: np.ndarray,
                    val_ratio: float = 0.1, seed: int = 42):
    """
    从训练集中划分验证集
    """
    rng = np.random.default_rng(seed)
    n = len(images)
    indices = rng.permutation(n)
    val_size = int(n * val_ratio)

    val_idx   = indices[:val_size]
    train_idx = indices[val_size:]

    return (images[train_idx], labels[train_idx],
            images[val_idx],   labels[val_idx])


def make_batches(images: np.ndarray, labels: np.ndarray,
                 batch_size: int = 128, shuffle: bool = True,
                 seed: int | None = None):
    """
    打乱生成 Mini-batch 迭代器
    """
    n = len(images)
    indices = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for start in range(0, n, batch_size):
        idx = indices[start: start + batch_size]
        yield images[idx], labels[idx]
