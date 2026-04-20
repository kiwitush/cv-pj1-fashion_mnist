# Fashion-MNIST 三层 MLP 分类器项目报告
**23307140100 郑乐怡**

**Github repo 链接**：

**模型权重下载地址**：

## 1. 项目概述及代码结构
本项目从零开始构建了一个三层全连接神经网络（MLP），在 Fashion-MNIST 数据集上实现 10 个类别的图像分类。
**前向传播、损失计算、反向传播和参数更新均使用纯 NumPy 手工实现**，不依赖 PyTorch、TensorFlow 等任何自动微分框架。

项目代码遵循模块化设计：

```
cv_pj1/
├── data.py          # 数据加载与预处理
├── model.py         # 模型定义
├── train.py         # 训练循环
├── search.py        # 超参数搜索（网格/随机）
├── evaluation.py    # 测试评估与混淆矩阵
├── visualize.py     # 可视化（训练曲线、权重、错例）
├── main.ipynb       # 一键运行全流程
├── data/            # Fashion-MNIST 数据集
├── checkpoints/     # 保存训练模型（best_model.npz、history.json）
├── random_search_results/  # 随机搜索日志
├── figures/         # 可视化结果
└── README.md        
```

## 2. 环境依赖及运行方式

#### 环境依赖
- **Python** >= 3.10
- **NumPy**：核心计算库
- **Matplotlib**：可视化（仅 `visualize.py` 需要）

#### 方式一：Jupyter Notebook

打开 `main.ipynb`，按顺序运行所有 Cell

```bash
jupyter notebook main.ipynb
```

#### 方式二：命令行脚本

**1. 超参数搜索**

```bash
python search.py
```

- 默认执行**随机搜索**，从搜索空间中随机采样超参数组合
- 搜索结果按验证准确率排序，保存到 `random_search_results/search_log.json`
- 可在 `search.py` 的 `__main__` 中修改 `param_grid` 自定义搜索空间
- 支持网格搜索和随机搜索两种模式

**2. 训练模型**

```bash
python train.py
```

- 自动下载 Fashion-MNIST 数据到 `data/` 目录
- 采用随机搜索最优配置：三层 MLP (784→256→128→10)，ReLU 激活，learning rate = 0.2，weight decay = 1e-4，30 个 Epoch
- 每个 Epoch 在验证集上评估，自动保存最优模型到 `checkpoints/best_model.npz`
- 训练历史保存到 `checkpoints/history.json`
  

**3. 测试评估**

```bash
python evaluation.py
```

- 自动从 `checkpoints/best_model.npz` 读取模型结构和权重
- 在测试集 (10000 张) 上推断，输出总体准确率和混淆矩阵

**4. 可视化分析**

```bash
python visualize.py
# 生成训练曲线
python visualize.py --action curves
# 权重可视化
python visualize.py --action weights
# 错例分析
python visualize.py --action errors
```


## 3. 数据集与预处理

### 3.1 Fashion-MNIST 数据集

Fashion-MNIST 是一个包含 10 个服饰类别的图像分类数据集，每张图像为 28×28 的灰度图，具体类别如下：

| 标签 | 类别        |
| ---- | ----------- |
| 0    | T-shirt/top |
| 1    | Trouser     |
| 2    | Pullover    |
| 3    | Dress       |
| 4    | Coat        |
| 5    | Sandal      |
| 6    | Shirt       |
| 7    | Sneaker     |
| 8    | Bag         |
| 9    | Ankle boot  |

![](figures/fashion_mnist.png)

**数据集划分：**

- 训练集：60,000 张图像
- 测试集：10,000 张图像

### 3.2 数据预处理
1. **数据归一化**：将像素值从 [0, 255] 缩放到 [0, 1] 区间
2. **数据划分**：从训练集中划分 10% 作为验证集（6,000 张），剩余 54,000 张作为实际训练集
3. **数据增强**：未进行任何数据增强，仅使用原始图像
4. **批处理**：支持 Mini-batch 训练，默认大小为 128



## 4. 模型架构及训练过程

### 4.1 模型架构

三层 MLP 网络包含一个输入层、两个隐藏层和一个输出层，具体维度如下：

| 层 | 维度 | 参数形状 | 激活函数 |
|----|------|----------|----------|
| 输入层 | $784$ (28×28 flatten) | - | - |
| 隐藏层 1 | $h_1$ (默认 $256$) | $W_1 \in \mathbb{R}^{784 \times h_1}$, $b_1 \in \mathbb{R}^{1 \times h_1}$ | $\sigma_1$ (ReLU / Sigmoid / Tanh) |
| 隐藏层 2 | $h_2$ (默认 $128$) | $W_2 \in \mathbb{R}^{h_1 \times h_2}$, $b_2 \in \mathbb{R}^{1 \times h_2}$ | $\sigma_2$ (同 $\sigma_1$) |
| 输出层 | $10$ | $W_3 \in \mathbb{R}^{h_2 \times 10}$, $b_3 \in \mathbb{R}^{1 \times 10}$ | softmax |

### 4.2 前向传播

**前向传播公式**
$$
\begin{aligned}
z_1 &= X W_1 + b_1, \quad a_1 = \sigma_1(z_1) \\
z_2 &= a_1 W_2 + b_2, \quad a_2 = \sigma_2(z_2) \\
z_3 &= a_2 W_3 + b_3, \quad \text{probs} = \text{softmax}(z_3)
\end{aligned}
$$

其中 $X \in \mathbb{R}^{N \times 784}$ 为输入矩阵，$\text{probs} \in \mathbb{R}^{N \times 10}$ 为各类别概率。

**激活函数**：支持 ReLU、Sigmoid、Tanh，通过 `activation` 参数切换

**权重初始化**：
- ReLU 使用 He 初始化：标准差 $\sqrt{2 / \text{fan\_in}}$
- Sigmoid/Tanh 使用 Xavier 初始化：标准差 $\sqrt{2 / (\text{fan\_in} + \text{fan\_out})}$

**输出 Softmax 实现**：为防止数值溢出，需要在指数上减去最大值：

```python
z_shifted = z - np.max(z, axis=1, keepdims=True)
exp_z = np.exp(z_shifted)
probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
```

### 4.3 反向传播

#### 损失函数

交叉熵损失 + L2 正则化 ：

$$
L = L_{CE}+L_{reg} = \frac{1}{N} \sum_{i=1}^{N} -\log(\text{probs}_{i, y_i}) + \frac{\lambda}{2} \left( \|W_1\|_F^2 + \|W_2\|_F^2 + \|W_3\|_F^2 \right)
$$

其中 $\lambda$ 为 L2 正则化系数，$\|\cdot\|_F$ 表示 Frobenius 范数。

#### 梯度推导

**1. 输出层梯度**

设 $z_3^{(i)} \in \mathbb{R}^{10}$ 为第 $i$ 个样本在输出层的 logits，$y_i \in \{0,1,\dots,9\}$ 为其真实标签。softmax 概率为：

$$
p_{i,k} = \frac{e^{z_{3,k}^{(i)}}}{\sum_{j=1}^{10} e^{z_{3,j}^{(i)}}}, \quad k=1,\dots,10
$$

计算 $\frac{\partial L_{\text{CE}}}{\partial z_{3,k}^{(i)}}$:

1. **当 $k = y_i$ 时**：
   $$
   \begin{aligned}
   \frac{\partial L_{\text{CE}}}{\partial z_{3,k}^{(i)}} 
   &= -\frac{1}{N} \cdot \frac{1}{p_{i,y_i}} \cdot \frac{\partial p_{i,y_i}}{\partial z_{3,k}^{(i)}} \\
   &= -\frac{1}{N} \cdot \frac{1}{p_{i,y_i}} \cdot p_{i,y_i}(1 - p_{i,y_i}) \\
   &= -\frac{1}{N}(1 - p_{i,y_i})
   \end{aligned}
   $$

2. **当 $k \neq y_i$ 时**：
   $$
   \begin{aligned}
   \frac{\partial L_{\text{CE}}}{\partial z_{3,k}^{(i)}}
   &= -\frac{1}{N} \cdot \frac{1}{p_{i,y_i}} \cdot \frac{\partial p_{i,y_i}}{\partial z_{3,k}^{(i)}} \\
   &= -\frac{1}{N} \cdot \frac{1}{p_{i,y_i}} \cdot (-p_{i,y_i}p_{i,k}) \\
   &= \frac{1}{N} p_{i,k}
   \end{aligned}
   $$

令 $\mathbf{I}_y$ 为 $N \times 10$ 的 one‑hot 矩阵（仅在第 $i$ 行的第 $y_i$ 列为 1，其余为 0），则可简写为：

$$
\frac{\partial L_{\text{CE}}}{\partial z_3} = \frac{1}{N} (\text{probs} - \mathbf{I}_y)
$$

**2. 第三层参数梯度**

**权重 $W_3$ 的梯度**：
由链式法则，
$$
\begin{aligned}
\frac{\partial L}{\partial W_3} &= \frac{\partial L}{\partial z_3} \cdot \frac{\partial z_3}{\partial W_3} + \frac{\partial L_{\text{reg}}}{\partial W_3} \\
&= a_2^\top dz_3 + \lambda W_3
\end{aligned}
$$

**偏置 $b_3$ 的梯度**：
$$
\frac{\partial L}{\partial b_3} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_3^{(i)}} = \sum_{i=1}^{N} dz_3^{(i)}
$$

**3. 第二隐藏层梯度**

首先计算损失对 $a_2$ 的梯度：

$$
\frac{\partial L}{\partial a_2} = dz_3 \, W_3^\top
$$

**激活函数导数公式**

本项目支持三种激活函数，其导数分别为：

- **ReLU**: $\sigma(z) = \max(0, z)$，导数 $\sigma'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}$
- **Sigmoid**: $\sigma(z) = \frac{1}{1+e^{-z}}$，导数 $\sigma'(z) = \sigma(z)(1-\sigma(z))$
- **Tanh**: $\sigma(z) = \tanh(z)$，导数 $\sigma'(z) = 1 - \tanh^2(z)$

由链式法则 $\frac{\partial L}{\partial z_\ell} = \frac{\partial L}{\partial a_\ell} \odot \sigma'(z_\ell)$，其中 $\odot$ 表示逐元素乘法。

则
$$
\frac{\partial L}{\partial z_2} = \frac{\partial L}{\partial a_2} \odot \sigma'(z_2)
$$

**4. 第二层参数梯度**

**权重 $W_2$ 的梯度**：
$$
\frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial z_2} \cdot \frac{\partial z_2}{\partial W_2} + \frac{\partial L_{\text{reg}}}{\partial W_2}
= a_1^\top dz_2 + \lambda W_2
$$

**偏置 $b_2$ 的梯度**：
$$
\frac{\partial L}{\partial b_2} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_2^{(i)}} = \sum_{i=1}^{N} dz_2^{(i)}
$$

**5. 第一隐藏层梯度**

类似地：

$$
\begin{aligned}
\frac{\partial L}{\partial a_1} &= dz_2 \, W_2^\top \\
\frac{\partial L}{\partial z_1} &= \frac{\partial L}{\partial a_1} \odot \sigma'(z_1)
\end{aligned}
$$

**6. 第一层参数梯度**

**权重 $W_1$ 的梯度**：
$$
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial z_1} \cdot \frac{\partial z_1}{\partial W_1} + \frac{\partial L_{\text{reg}}}{\partial W_1}= X^\top dz_1 + \lambda W_1
$$

**偏置 $b_1$ 的梯度**：
$$
\frac{\partial L}{\partial b_1} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_1^{(i)}} = \sum_{i=1}^{N} dz_1^{(i)}
$$

#### 参数更新

基于上述梯度公式使用 SGD 更新：

$$
\begin{aligned}
W_1 &\leftarrow W_1 - \eta \frac{\partial L}{\partial W_1}, \quad b_1 \leftarrow b_1 - \eta \frac{\partial L}{\partial b_1} \\
W_2 &\leftarrow W_2 - \eta \frac{\partial L}{\partial W_2}, \quad b_2 \leftarrow b_2 - \eta \frac{\partial L}{\partial b_2} \\
W_3 &\leftarrow W_3 - \eta \frac{\partial L}{\partial W_3}, \quad b_3 \leftarrow b_3 - \eta \frac{\partial L}{\partial b_3}
\end{aligned}
$$


## 5. 训练策略与超参数

**优化器**
采用 SGD 优化器，未使用 RMSProp、Adam 等更高级优化算法。

**学习率衰减**
使用阶梯式学习率衰减（Step Decay）：
- 初始学习率：$lr_{\text{init}}$
- 衰减系数：$\gamma = 0.95$
- 衰减周期：每 5 个 epoch 衰减一次

衰减公式：
$$
lr_{\text{current}} = lr_{\text{init}} \times \gamma^{\lfloor \text{epoch} / 5 \rfloor}
$$

**正则化**
采用 L2 正则化（权重衰减）防止过拟合，正则化强度 $\lambda$ 作为超参数进行搜索。

**训练策略**
训练固定 30 个 epoch，每个 epoch 结束后在验证集上评估，自动保存验证集准确率最高的模型权重。



## 6. 实验设置

### 6.1 随机搜索

为找到最优超参数组合，执行**随机搜索**，搜索空间如下：

| 超参数 | 搜索值 |
|--------|--------|
| 学习率 (lr) | [0.1, 0.15, 0.2] |
| 第一隐藏层大小 (hidden1) | [128, 256] |
| 第二隐藏层大小 (hidden2) | [64, 128] |
| L2 正则化强度 (weight_decay) | [0.0001, 0.001] |
| 激活函数 | ["relu", "tanh"] |

总组合数：$3 \times 2 \times 2 \times 2 \times 2 = 48$ 

**随机搜索配置**：
- 试验次数: **30**
- 无放回抽样：确保每个超参数组合只被试验一次
- 每个组合训练 15 个 epoch，记录最佳验证集准确率和对应 epoch

根据随机搜索结果，最优超参数组合为：
- **学习率**：0.2
- **隐藏层大小**：256 → 128
- **L2 正则化强度**：0.0001
- **激活函数**：ReLU
- **最佳验证准确率**：89.88%（第12个epoch）


随机搜索结果（验证准确率前10名，共30个试验）：

| 排名 | 学习率 | hidden1 | hidden2 | weight_decay | 激活函数 | 验证准确率 | 最佳epoch |
|------|--------|---------|---------|--------------|----------|------------|-----------|
| 1 | 0.2 | 256 | 128 | 0.0001 | ReLU | 89.88% | 12 |
| 2 | 0.2 | 256 | 64 | 0.0001 | ReLU | 89.73% | 12 |
| 3 | 0.15 | 256 | 128 | 0.0001 | ReLU | 89.48% | 14 |
| 4 | 0.15 | 128 | 64 | 0.0001 | Tanh | 89.33% | 14 |
| 5 | 0.15 | 256 | 64 | 0.0001 | ReLU | 89.30% | 12 |
| 6 | 0.15 | 256 | 64 | 0.0001 | Tanh | 89.30% | 12 |
| 7 | 0.15 | 256 | 128 | 0.001 | ReLU | 89.27% | 12 |
| 8 | 0.15 | 128 | 64 | 0.0001 | ReLU | 89.20% | 12 |
| 9 | 0.2 | 128 | 128 | 0.0001 | Tanh | 89.18% | 14 |
| 10 | 0.2 | 256 | 128 | 0.0001 | Tanh | 89.17% | 12 |

**超参数影响分析**：

总体的准确率都较高，可观察到：
1. **学习率**：较大的学习率表现更好
2. **隐藏层大小**：较大的第一隐藏层优于较小的
3. **激活函数**：ReLU 表现优于 Tanh
4. **L2 正则化**：较小的正则化强度显著优于较大的

### 6.2 实验配置
超参数采用随机搜索下的最优配置
- **隐藏层大小**：$h_1 = 256$, $h_2 = 128$
- **激活函数**：ReLU
- **初始学习率**：0.2
- **L2 正则化强度（学习率衰减）**：$1 \times 10^{-4}$
- **batch 大小**：128
- **epoch 数**：30
- **验证集比例**：10% (6,000 张)

## 7. 实验结果

### 7.1 训练曲线可视化

![训练曲线](figures/training_curves.png)

训练过程中，训练集和验证集的损失（Loss）及准确率（Accuracy）变化如上图所示

可以观察到：
1. **训练损失**：持续下降，从 0.62 降至 0.15，表明模型在训练集上持续学习
2. **验证损失**：在前 5 个 epoch 快速下降后缓慢下降，最后几个 epoch 有上升，存在过拟合趋势
3. **训练准确率**：从 77.4% 稳步上升至 94.4%
4. **验证准确率**：在前 12 个 epoch 快速提升至 89.9%，后续在 87.5%-90% 区间波动

### 7.2 混淆矩阵分析
导入训练好的最优模型权重，在测试集上进行评估，总体准确率为 **89.03%**

可视化混淆矩阵：
<img src="figures/confusion_matrix.png" alt="混淆矩阵" style="zoom:40%;" />

计算出各分类的精确率（Precision）和召回率（Recall）：

| 类别 | 精确率 | 召回率 | 分析 |
|------|--------|--------|------|
| T-shirt/top | 82.85% | 83.60% | 易与 Shirt 混淆 |
| Trouser | 99.08% | 96.90% | 分类效果最好，几乎没有错判 |
| Pullover | 83.86% | 79.50% | 易与 Coat、Shirt混淆 |
| Dress | 91.53% | 86.40% | 分类效果尚可，可能与 T-shirt、Coat、Shirt混淆 |
| Coat | 80.02% | 82.90% | 易与 Pullover 混淆 |
| Sandal | 97.17% | 96.20% | 分类效果优秀 |
| Shirt | 70.04% | 75.50% | 最难分类，易与T-shirt、Pullover、Coat 混淆 |
| Sneaker | 94.78% | 96.30% | 分类效果优秀 |
| Bag | 97.09% | 96.70% | 分类效果优秀 |
| Ankle boot | 95.82% | 96.30% | 分类效果优秀 |

观察到：
- **衬衫 （Shirt）** 是分类难度最大的类别
- **裤子（Trouser）** 不存在同类物品，分类效果最好
- **鞋类（Sandal、Sneaker、Ankle boot）** 分类效果优秀
- **上衣类（T-shirt/top、Pullover、Coat、Shirt）和 Dress** 外形相近，极易混淆


## 8. 可视化分析

### 8.1 权重可视化

<img src="figures/weight_visualization_fig1.png" style="zoom: 20%;" /> <img src="figures/weight_visualization_fig2.png" style="zoom:20%;" /> 
<img src="figures/weight_visualization_fig3.png" style="zoom:20%;" /> <img src="figures/weight_visualization_fig4.png" style="zoom: 20%;" /> 

将第一隐藏层的权重矩阵 $W_1 \in \mathbb{R}^{784 \times 256}$ 的每个神经元权重向量恢复为 28×28 的图像，可以观察到：

部分神经元学习到了类似边缘检测器的特征，可以看出衣服的大致形状



### 8.2 错例分析

<img src="figures/error_analysis.png" alt="错例分析" style="zoom: 33%;" />

从测试集中随机选取 25 个分类错误的样本进行分析，可以发现：

1. **上衣类** T-shirt/top 和 Shirt 的特征相似，区分困难，经常被误分
2. **鞋类** Sandal、Sneaker 和 Ankle boot 容易混淆
3. **Dress** 容易和上衣外套类混淆

这些观察与混淆矩阵的分析结果一致，轮廓相似的大类（如上衣类、鞋类）下靠细节区分具体类别是主要难点所在


## 9. 思考讨论

### 9.1 性能评估

使用最优超参数配置训练的模型在 Fashion-MNIST 测试集上达到 **89.03%** 的准确率，分类效果已经较为良好，但相比 CNN 等架构仍有一定差距

**性能差距分析**：
1. **优化算法**：仅使用基础 SGD，未采用 Momentum、Adam 等高级优化器
2. **数据增强**：未应用任何数据增强技术
3. **网络深度**：仅使用三层网络，较浅
4. **调参限制**：超参数搜索空间有限

### 9.2 改进空间

1. **优化算法**：实现 Momentum、RMSProp、Adam 等优化器
2. **数据增强**：添加随机裁剪、旋转、水平翻转等数据增强
3. **正则化技术**：尝试 Dropout、Batch Normalization
4. **学习率调度**：实现余弦退火、预热等高级调度策略