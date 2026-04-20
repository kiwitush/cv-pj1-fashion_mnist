# Fashion-MNIST MLP 分类器

从零开始构建三层神经网络分类器，在 Fashion-MNIST 数据集上实现图像分类

**全部前向传播、损失计算、反向传播和参数更新均使用纯 NumPy 实现**，不使用 PyTorch、TensorFlow、JAX、Keras 等任何自动微分框架

## 项目结构

```
cv_pj1/
├── data.py          # 数据加载与预处理
├── model.py         # 模型定义
├── train.py         # 训练循环
├── search.py        # 超参数查找
├── evaluation.py    # 测试评估
├── visualize.py     # 可视化
├── main.ipynb       # 一键运行全流程
├── data/            # Fashion-MNIST 数据集（首次运行自动下载）
├── checkpoints/     # 训练产物（best_model.npz、history.json）
├── search_results/  # 超参数搜索日志
├── figures/         # 可视化图片输出
└── README.md
```

## 环境依赖

- **Python** >= 3.10
本项目在 Python = 3.10.18 下运行
- **NumPy** — 核心计算（矩阵运算、前向/反向传播）
- **Matplotlib** — 可视化绘图（仅 `visualize.py` 需要）

> 其余为 Python 标准库依赖，无需额外安装

## 运行方式

### 方式一：Jupyter Notebook

打开 `main.ipynb`，按顺序运行所有 Cell

```bash
jupyter notebook main.ipynb
```

### 方式二：命令行脚本

#### 1. 训练模型

```bash
python train.py
```

- 自动下载 Fashion-MNIST 数据到 `data/` 目录
- 默认配置：三层 MLP (784→256→128→10)，ReLU 激活，learning rate = 0.1，weight decay = 1e-4, 30 个 Epoch
- 每个 Epoch 在验证集上评估，自动保存最优模型到 `checkpoints/best_model.npz`
- 训练历史保存到 `checkpoints/history.json`

### 2. 超参数搜索

```bash
python search.py
```

- 默认执行网格搜索，遍历学习率、隐藏层大小、L2 正则化强度的组合
- 搜索结果按验证准确率排序，保存到 `search_results/search_log.json`
- 可在 `search.py` 的 `__main__` 中修改 `param_grid` 自定义搜索空间
- 可采用随机搜索

### 3. 测试评估

```bash
python evaluation.py
```

- 自动从 `checkpoints/best_model.npz` 读取模型结构和权重
- 在测试集 (10000 张) 上推断，输出总体准确率和混淆矩阵

### 4. 可视化分析

```bash
python visualize.py

# 生成训练曲线
python visualize.py --action curves

# 权重可视化
python visualize.py --action weights

# 错例分析
python visualize.py --action errors
```


