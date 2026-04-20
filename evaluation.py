"""
测试评估模块
- 加载最优模型权重
- 在测试集上前向推断
- 计算分类准确率
- 计算并打印 10 类混淆矩阵
"""

import numpy as np
import os

from data import load_fashion_mnist, CLASS_NAMES, make_batches
from model import MLP


def predict(model: MLP, images: np.ndarray,
            batch_size: int = 512) -> np.ndarray:
    """
    批量前向推断，返回预测类别
    """
    all_preds = []
    dummy_labels = np.zeros(len(images), dtype=np.int64)
    for X_batch, _ in make_batches(images, dummy_labels, batch_size,
                                   shuffle=False):
        probs = model.forward(X_batch)
        # 找出最大值所在的索引编号
        all_preds.append(np.argmax(probs, axis=1))
    return np.concatenate(all_preds)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int = 10) -> np.ndarray:
    """
    计算混淆矩阵
    cm[i, j] = 真实类别为 i、预测为 j 的样本数
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_confusion_matrix(cm: np.ndarray, class_names: list[str]):
    num_classes = len(class_names)
    header = f"{'':>14s}" + "".join(f"{name:>12s}" for name in class_names) + f"  |{'Recall':>7s}"
    print(header)
    print("-" * len(header))
    for i in range(num_classes):
        row = f"{class_names[i]:>14s}"
        for j in range(num_classes):
            row += f"{cm[i, j]:>12d}"
        # 计算召回率
        row_total = cm[i].sum()
        row_acc = cm[i, i] / row_total if row_total > 0 else 0
        row += f"  | {row_acc:.2%}"
        print(row)
    print()

    # 计算准确率
    print(f"{'Precision':>14s}", end="")
    for j in range(num_classes):
        col_total = cm[:, j].sum()
        prec = cm[j, j] / col_total if col_total > 0 else 0
        print(f"{prec:>12.2%}", end="")
    print()


def visualize_cm_heatmap(cm: np.ndarray, class_names: list[str] | None = None,
                         save_path: str = "figures/confusion_matrix.png",
                         figsize: tuple = (10, 8), cmap: str = "Blues"):
    """
    绘制混淆矩阵热力图
    """
    import matplotlib.pyplot as plt
    import os

    if class_names is None:
        from data import CLASS_NAMES
        class_names = CLASS_NAMES

    num_classes = len(class_names)

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap=cmap)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # 在每个单元格中显示数值
    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=8, color=color)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def evaluate_test(model_path: str = "checkpoints/best_model.npz",
                  hidden1: int = 256, hidden2: int = 128,
                  activation: str = "relu",
                  data_dir: str = "data"):
    """
    加载最优模型，在测试集上评估
    """
    # 1. 加载数据
    print("Loading Fashion-MNIST ...")
    data = load_fashion_mnist(data_dir)
    test_images = data["test_images"]
    test_labels = data["test_labels"]
    print(f"  Test set: {len(test_images)} samples\n")

    # 2. 创建模型并加载权重
    model = MLP(input_dim=784, hidden1=hidden1, hidden2=hidden2,
                output_dim=10, activation=activation)
    model.load(model_path)

    # 3. 推断
    preds = predict(model, test_images)

    # 4. 计算准确率
    accuracy = np.mean(preds == test_labels)
    print(f"Test Accuracy: {accuracy:.4f} ({np.sum(preds == test_labels)}"
          f"/{len(test_labels)})\n")

    # 5. 混淆矩阵
    cm = confusion_matrix(test_labels, preds)
    print("Confusion Matrix (rows=true, cols=predicted):\n")
    print_confusion_matrix(cm, CLASS_NAMES)

    return accuracy, cm, preds


if __name__ == "__main__":
    import sys

    model_path = "checkpoints/best_model.npz"
    data_dir = "data"

    # 从 .npz 文件读取模型结构元数据
    try:
        npz_data = np.load(model_path)
        hidden1 = int(npz_data["hidden1"])
        hidden2 = int(npz_data["hidden2"])
        activation = str(npz_data["activation"])
        npz_data.close()
        print(f"Loaded model metadata: hidden1={hidden1}, hidden2={hidden2}, activation={activation}")
    except FileNotFoundError:
        print(f"错误：模型文件 {model_path} 不存在")
        print("请先训练")
        sys.exit(1)
    except KeyError as e:
        print(f"错误：模型文件缺少元数据字段 {e}")
        sys.exit(1)

    # 调用评估函数
    evaluate_test(
        model_path=model_path,
        hidden1=hidden1,
        hidden2=hidden2,
        activation=activation,
        data_dir=data_dir,
    )
