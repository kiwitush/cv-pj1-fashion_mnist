"""
训练模块 
- 交叉熵损失 + L2 正则化
- 手工计算反向传播
- SGD 优化器
- 学习率衰减
- 每个 Epoch 在验证集上评估，自动保存最优模型
"""

import numpy as np
import os
import json
import time

from data import load_fashion_mnist, train_val_split, make_batches
from model import MLP


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray,
                       model: MLP, weight_decay: float = 0.0) -> float:
    """
    带 L2 正则化的交叉熵损失
    - weight_decay : L2 正则化系数 λ
    total loss = original loss + 0.5 * λ * ΣW^2
    """
    N = len(labels)
    eps = 1e-12 # 防止溢出
    correct_log_probs = -np.log(probs[np.arange(N), labels] + eps)
    data_loss = np.mean(correct_log_probs)

    reg_loss = 0.0
    if weight_decay > 0:
        reg_loss = 0.5 * weight_decay * (
            np.sum(model.W1 ** 2) +
            np.sum(model.W2 ** 2) +
            np.sum(model.W3 ** 2)
        )

    return data_loss + reg_loss


# 反向传播
def backward(model: MLP, labels: np.ndarray,
             weight_decay: float = 0.0) -> dict:
    """
    反向传播
    手动计算所有参数的梯度
    """
    
    cache = model.cache
    X     = cache["X"]       
    z1    = cache["z1"]      
    a1    = cache["a1"]      
    z2    = cache["z2"]   
    a2    = cache["a2"]    
    probs = cache["probs"]  
    N = X.shape[0]

    # ---- 输出层 ----
    dz3 = probs.copy()                          
    dz3[np.arange(N), labels] -= 1.0             
    dz3 /= N                                        

    # 第三层参数梯度
    dW3 = a2.T @ dz3 + weight_decay * model.W3      
    db3 = np.sum(dz3, axis=0, keepdims=True)         

    # 第二隐藏层 
    da2 = dz3 @ model.W3.T                     
    dz2 = da2 * model.act_deriv(z2)             

    # 第二层参数梯度
    dW2 = a1.T @ dz2 + weight_decay * model.W2      
    db2 = np.sum(dz2, axis=0, keepdims=True)         

    # 第一隐藏层
    da1 = dz2 @ model.W2.T                         
    dz1 = da1 * model.act_deriv(z1)                 

    # 第一层参数梯度
    dW1 = X.T @ dz1 + weight_decay * model.W1       
    db1 = np.sum(dz1, axis=0, keepdims=True)       

    return {
        "dW1": dW1, "db1": db1,
        "dW2": dW2, "db2": db2,
        "dW3": dW3, "db3": db3,
    }


# SGD 优化器
def sgd_update(model: MLP, grads: dict, lr: float):
    """
    SGD 参数更新
    θ ← θ - lr * ∂L/∂θ
    """
    model.W1 -= lr * grads["dW1"]
    model.b1 -= lr * grads["db1"]
    model.W2 -= lr * grads["dW2"]
    model.b2 -= lr * grads["db2"]
    model.W3 -= lr * grads["dW3"]
    model.b3 -= lr * grads["db3"]


# 评估
def evaluate(model: MLP, images: np.ndarray, labels: np.ndarray,
             batch_size: int = 512) -> tuple[float, float]:
    # 评估时不需要正则项
    total_loss = 0.0
    correct_num = 0
    n = len(labels)

    for X_batch, y_batch in make_batches(images, labels, batch_size,
                                         shuffle=False):
        probs = model.forward(X_batch)
        total_loss += cross_entropy_loss(probs, y_batch, model, 0.0) * len(y_batch)
        preds = np.argmax(probs, axis=1)
        correct_num += np.sum(preds == y_batch)
    loss = total_loss / n
    accuracy = correct_num / n
    return loss, accuracy


# 学习率衰减
def lr_schedule(lr_init: float, epoch: int, decay_rate: float = 0.95,
                decay_every: int = 5) -> float:
    """阶梯式学习率衰减"""
    return lr_init * (decay_rate ** (epoch // decay_every))


# 训练主循环
def train(model: MLP, train_images: np.ndarray, train_labels: np.ndarray,
          val_images: np.ndarray, val_labels: np.ndarray,
          epochs: int = 30, batch_size: int = 128,
          lr: float = 0.2, weight_decay: float = 1e-4,
          decay_rate: float = 0.95, decay_every: int = 5,
          save_dir: str = "checkpoints",
          verbose: bool = True) -> dict:

    os.makedirs(save_dir, exist_ok=True)
    best_val_acc = 0.0
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc":  [],
        "lr": [],
    }

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = lr_schedule(lr, epoch - 1, decay_rate, decay_every)

        # 训练一个 Epoch 
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_samples = 0

        for X_batch, y_batch in make_batches(train_images, train_labels,
                                              batch_size, shuffle=True,
                                              seed=epoch):
            bs = len(y_batch)
            # 前向传播
            probs = model.forward(X_batch)
            # 计算损失
            loss = cross_entropy_loss(probs, y_batch, model, weight_decay)
            data_loss = cross_entropy_loss(probs, y_batch, model, 0.0)
            # 反向传播
            grads = backward(model, y_batch, weight_decay)
            # 参数更新
            sgd_update(model, grads, current_lr)

            epoch_loss += data_loss * bs
            epoch_correct += np.sum(np.argmax(probs, axis=1) == y_batch)
            epoch_samples += bs

        train_loss = epoch_loss / epoch_samples
        train_acc  = epoch_correct / epoch_samples

        # 验证集评估 
        val_loss, val_acc = evaluate(model, val_images, val_labels)

        # 记录历史 
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0

        if verbose:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"lr={current_lr:.5f} | "
                  f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f} | "
                  f"{elapsed:.1f}s")

        # 保存最优模型 
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(os.path.join(save_dir, "best_model.npz"))
            if verbose:
                print(f"New best val_acc = {best_val_acc:.4f}, model saved.")

    # 保存训练历史
    history_path = os.path.join(save_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    if verbose:
        print(f"\nTraining complete. Best val_acc = {best_val_acc:.4f}")
        print(f"History saved to {history_path}")

    return history


if __name__ == "__main__":
    # 1. 加载数据
    print("Loading Fashion-MNIST ...")
    data = load_fashion_mnist("data")
    train_imgs, train_lbls, val_imgs, val_lbls = train_val_split(
        data["train_images"], data["train_labels"], val_ratio=0.1, seed=42
    )
    print(f"  Train: {len(train_imgs)}, Val: {len(val_imgs)}, "
          f"Test: {len(data['test_images'])}")

    # 2. 创建模型
    model = MLP(input_dim=784, hidden1=256, hidden2=128,
                output_dim=10, activation="relu", seed=42)
    print(f"Model: MLP(784-256-128-10, activation=relu)\n")

    # 3. 训练
    history = train(
        model, train_imgs, train_lbls, val_imgs, val_lbls,
        epochs=30, batch_size=128,
        lr=0.2, weight_decay=1e-4,
        decay_rate=0.95, decay_every=5,
        save_dir="checkpoints",
    )
