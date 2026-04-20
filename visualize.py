"""
可视化
1. 训练曲线：Training/Validation Loss, Validation Accuracy
2. 权重可视化：第一隐藏层权重恢复为 28*28 并绘制热力图
3. 错例分析：展示分类错误样本
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import os

from data import load_fashion_mnist, CLASS_NAMES
from model import MLP
from evaluation import predict


# 1. 训练曲线
def plot_training_curves(history_path: str = "checkpoints/history.json",
                         save_path: str = "figures/training_curves.png"):
    """
    绘制 Training Loss、Validation Loss 和 Validation Accuracy 曲线
    """
    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 曲线
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   "r-s", markersize=3, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy 曲线
    ax2.plot(epochs, history["train_acc"], "b-o", markersize=3, label="Train Acc")
    ax2.plot(epochs, history["val_acc"],   "r-s", markersize=3, label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved to {save_path}")


# 2. 权重可视化
def plot_weights(model_path: str = "checkpoints/best_model.npz",
                 num_neurons: int = 256,
                 neurons_per_figure: int = 64,
                 save_path: str = "figures/weight_visualization.png"):
    """
    提取第一隐藏层权重矩阵 W1
    将每个神经元的权重向量恢复为图像尺寸并绘制
    """
    data = np.load(model_path)
    W1 = data["W1"]  # (784, hidden1)
    hidden1 = W1.shape[1]
    num_show = min(num_neurons, hidden1)

    num_figures = (num_show + neurons_per_figure - 1) // neurons_per_figure
    cols_per_fig = 8
    rows_per_fig = (neurons_per_figure + cols_per_fig - 1) // cols_per_fig

    for fig_idx in range(num_figures):
        start = fig_idx * neurons_per_figure
        end = min(start + neurons_per_figure, num_show)
        neurons_this_fig = end - start

        rows = rows_per_fig
        cols = cols_per_fig

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
        plt.set_cmap('gray')
        axes = axes.flatten()

        for i in range(len(axes)):
            ax = axes[i]
            ax.axis("off")
            if i < neurons_this_fig:
                neuron_idx = start + i
                # 取第 neuron_idx 个神经元的权重并 Reshape 为 28×28
                w = W1[:, neuron_idx].reshape(28, 28)
                ax.imshow(w, cmap="Greys", interpolation="nearest", vmin=w.min(), vmax=w.max())
                ax.set_title(f"#{neuron_idx}", fontsize=7)

        plt.suptitle(f"First Hidden Layer Weights (neurons {start}-{end-1})",
                     fontsize=12, y=1.01)
        plt.tight_layout()

        # 为每张图生成独立的保存路径
        if num_figures == 1:
            fig_save_path = save_path
        else:
            base, ext = os.path.splitext(save_path)
            fig_save_path = f"{base}_fig{fig_idx+1}{ext}"

        os.makedirs(os.path.dirname(fig_save_path), exist_ok=True)
        plt.savefig(fig_save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved to {fig_save_path}")


# 3. 错例分析
def plot_error_analysis(model_path: str = "checkpoints/best_model.npz",
                        hidden1: int = 256, hidden2: int = 128,
                        activation: str = "relu",
                        num_errors: int = 25,
                        save_path: str = "figures/error_analysis.png",
                        data_dir: str = "data"):
    """
    从测试集中筛选分类错误样本
    """
    # 加载数据和模型
    data = load_fashion_mnist(data_dir)
    test_images = data["test_images"]
    test_labels = data["test_labels"]

    model = MLP(input_dim=784, hidden1=hidden1, hidden2=hidden2,
                output_dim=10, activation=activation)
    model.load(model_path)

    preds = predict(model, test_images)

    # 筛选错误样本
    wrong_mask = preds != test_labels
    wrong_indices = np.where(wrong_mask)[0]
    print(f"Total errors: {len(wrong_indices)}/{len(test_labels)} "
          f"({len(wrong_indices)/len(test_labels):.2%})")

    # 随机抽取 num_errors 个
    rng = np.random.default_rng(42)
    show_indices = rng.choice(wrong_indices,
                              size=min(num_errors, len(wrong_indices)),
                              replace=False)

    cols = 5
    rows = (len(show_indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 3))
    axes = axes.flatten()

    for i in range(len(axes)):
        ax = axes[i]
        ax.axis("off")
        if i < len(show_indices):
            idx = show_indices[i]
            img = test_images[idx].reshape(28, 28)
            true_label = CLASS_NAMES[test_labels[idx]]
            pred_label = CLASS_NAMES[preds[idx]]

            ax.imshow(img, cmap="gray")
            ax.set_title(f"True: {true_label}\nPred: {pred_label}",
                         fontsize=8, color="red")

    plt.suptitle("Misclassified Samples", fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualization & Analysis")
    parser.add_argument("--action", default="all",
                        choices=["curves", "weights", "errors", "all"],
                        help="Which visualization to generate")
    parser.add_argument("--history", default="checkpoints/history.json")
    parser.add_argument("--model", default="checkpoints/best_model.npz")
    parser.add_argument("--hidden1", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=128)
    parser.add_argument("--activation", default="relu")
    args = parser.parse_args()

    os.makedirs("figures", exist_ok=True)

    if args.action in ("curves", "all"):
        plot_training_curves(args.history)

    if args.action in ("weights", "all"):
        plot_weights(args.model)

    if args.action in ("errors", "all"):
        plot_error_analysis(args.model, args.hidden1, args.hidden2,
                            args.activation)
