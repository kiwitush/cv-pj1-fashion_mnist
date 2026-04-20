"""
超参数查找模块 
- 支持网格搜索和随机搜索 
- 调节：学习率、隐藏层大小、L2 正则化强度、激活函数
- 记录并输出不同超参数组合下的性能变化
"""

import numpy as np
import itertools
import json
import os
import time

from data import load_fashion_mnist, train_val_split
from model import MLP
from train import train


def grid_search(train_images, train_labels, val_images, val_labels,
                param_grid: dict, epochs: int = 15, batch_size: int = 128,
                save_dir: str = "grid_search_results"):
    """
    网格搜索：遍历所有超参数组合
    """
    os.makedirs(save_dir, exist_ok=True)

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    total = len(combos)

    print(f"Grid Search: {total} combinations, {epochs} epochs each.\n")

    results = []

    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        lr           = params.get("lr", 0.1)
        hidden1      = params.get("hidden1", 256)
        hidden2      = params.get("hidden2", 128)
        weight_decay = params.get("weight_decay", 1e-4)
        activation   = params.get("activation", "relu")

        print(f"[{i}/{total}] {params}")
        t0 = time.time()

        model = MLP(input_dim=784, hidden1=hidden1, hidden2=hidden2,
                    output_dim=10, activation=activation, seed=42)

        # 训练
        ckpt_dir = os.path.join(save_dir, f"run_{i:03d}")
        history = train(
            model, train_images, train_labels, val_images, val_labels,
            epochs=epochs, batch_size=batch_size,
            lr=lr, weight_decay=weight_decay,
            save_dir=ckpt_dir, verbose=False,
        )

        best_val_acc = max(history["val_acc"])
        best_epoch   = int(np.argmax(history["val_acc"])) + 1
        elapsed = time.time() - t0

        entry = {
            **params,
            "best_val_acc": best_val_acc,
            "best_epoch":   best_epoch,
            "time_s":       round(elapsed, 1),
        }
        results.append(entry)
        print(f"  -> best_val_acc = {best_val_acc:.4f} (epoch {best_epoch}), "
              f"{elapsed:.1f}s\n")

    # 按验证准确率排序
    results.sort(key=lambda x: x["best_val_acc"], reverse=True)

    # 保存日志
    log_path = os.path.join(save_dir, "search_log.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print("Search complete. Top 5 results:")
    for rank, r in enumerate(results[:5], 1):
        print(f"  #{rank} val_acc={r['best_val_acc']:.4f} | {r}")
    print(f"\nFull log saved to {log_path}")

    return results


def random_search(train_images, train_labels, val_images, val_labels,
                  param_distributions: dict, n_trials: int = 25,
                  epochs: int = 15, batch_size: int = 128,
                  save_dir: str = "random_search_results", seed: int = 42):
    """
    随机搜索：
    从所有可能的超参数组合中随机选择 n_trials 个不同的组合进行试验
    """
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 生成所有可能的超参数组合
    keys = list(param_distributions.keys())
    values = list(param_distributions.values())
    all_combos = list(itertools.product(*values))
    total_combos = len(all_combos)

    # 检查 n_trials 是否超过总组合数
    if n_trials > total_combos:
        print(f"Warning: n_trials ({n_trials}) > total combinations ({total_combos}). "
              f"Using all {total_combos} unique combinations instead.")
        n_trials = total_combos

    # 随机打乱所有组合并选择前 n_trials 个
    shuffled_indices = rng.permutation(total_combos)
    selected_indices = shuffled_indices[:n_trials]
    selected_combos = [all_combos[i] for i in selected_indices]

    print(f"Random Search (without replacement): {n_trials} unique trials, {epochs} epochs each.")
    print(f"Total possible combinations: {total_combos}\n")

    results = []

    for i, combo in enumerate(selected_combos, 1):
        params = dict(zip(keys, combo))

        lr           = params.get("lr", 0.1)
        hidden1      = int(params.get("hidden1", 256))
        hidden2      = int(params.get("hidden2", 128))
        weight_decay = params.get("weight_decay", 1e-4)
        activation   = params.get("activation", "relu")

        print(f"[{i}/{n_trials}] {params}")
        t0 = time.time()

        model = MLP(input_dim=784, hidden1=hidden1, hidden2=hidden2,
                    output_dim=10, activation=activation, seed=42)

        ckpt_dir = os.path.join(save_dir, f"run_{i:03d}")
        history = train(
            model, train_images, train_labels, val_images, val_labels,
            epochs=epochs, batch_size=batch_size,
            lr=lr, weight_decay=weight_decay,
            save_dir=ckpt_dir, verbose=False,
        )

        best_val_acc = max(history["val_acc"])
        best_epoch   = int(np.argmax(history["val_acc"])) + 1
        elapsed = time.time() - t0

        entry = {
            **params,
            "best_val_acc": best_val_acc,
            "best_epoch":   best_epoch,
            "time_s":       round(elapsed, 1),
        }
        results.append(entry)
        print(f"  -> best_val_acc = {best_val_acc:.4f} (epoch {best_epoch}), "
              f"{elapsed:.1f}s\n")

    results.sort(key=lambda x: x["best_val_acc"], reverse=True)

    log_path = os.path.join(save_dir, "search_log.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print("Search complete. Top 5 results:")
    for rank, r in enumerate(results[:5], 1):
        print(f"  #{rank} val_acc={r['best_val_acc']:.4f} | {r}")
    print(f"\nFull log saved to {log_path}")

    return results


if __name__ == "__main__":
    data = load_fashion_mnist("data")
    train_imgs, train_lbls, val_imgs, val_lbls = train_val_split(
        data["train_images"], data["train_labels"], val_ratio=0.1, seed=42
    )

    param_grid = {
        "lr":           [0.1, 0.15, 0.2],
        "hidden1":      [128, 256],
        "hidden2":      [64, 128],
        "weight_decay": [1e-4, 1e-3],
        "activation":   ["relu","tanh"],
    }

    random_search(
        train_imgs, train_lbls, val_imgs, val_lbls,
        param_distributions=param_grid,
        n_trials=30,
        epochs=15,
        batch_size=128,
        save_dir="random_search_results",
    )
