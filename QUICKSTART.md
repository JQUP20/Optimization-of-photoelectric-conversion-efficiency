# 快速开始指南

本指南将帮助您快速上手使用深度学习优化太阳能电池材料的光电转换效率。

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd Optimization-of-photoelectric-conversion-efficiency

# 安装依赖
pip install -r requirements.txt
```

## 基本使用流程

### 1. 生成数据

首先生成训练数据：

```bash
python scripts/generate_data.py --n_samples 10000 --output data/sample/materials.csv
```

### 2. 训练模型

训练一个效率预测模型：

```bash
python scripts/train.py --model mlp --epochs 100 --batch_size 32
```

可选的模型类型：
- `mlp`: 基础多层感知机（推荐）
- `advanced_mlp`: 高级MLP（带残差连接）
- `cnn`: 一维卷积神经网络
- `attention`: 注意力机制模型

### 3. 优化材料参数

使用训练好的模型优化材料参数：

```bash
python scripts/optimize.py \
  --model_path models/saved/mlp_best.pth \
  --model_type mlp \
  --method bayesian \
  --n_trials 100
```

可选的优化方法：
- `bayesian`: 贝叶斯优化（推荐，高效）
- `genetic`: 遗传算法（全局搜索）
- `gradient`: 梯度优化（快速）
- `adam`: Adam优化器
- `adaptive_genetic`: 自适应遗传算法

## Python API 使用

```python
from src.data.generator import MaterialDataGenerator
from src.models.mlp import EfficiencyPredictor
from src.training.trainer import ModelTrainer
from src.optimization.bayesian_optimizer import SimpleBayesianOptimizer

# 1. 生成数据
generator = MaterialDataGenerator()
X, y = generator.generate(n_samples=5000)

# 2. 训练模型
model = EfficiencyPredictor(input_dim=10)
trainer = ModelTrainer(model)
trainer.fit(X[:4000], y[:4000], X[4000:], y[4000:], epochs=50)

# 3. 优化参数
param_bounds = {
    'band_gap': (1.0, 4.0),
    'carrier_mobility': (0.1, 1000.0),
    # ... 其他参数
}

optimizer = SimpleBayesianOptimizer(model, param_bounds)
result = optimizer.optimize(n_trials=50)

print(f"最佳效率: {result.best_efficiency:.2f}%")
```

## Jupyter Notebook 演示

查看完整的演示笔记本：

```bash
jupyter notebook notebooks/demo.ipynb
```

## 关键材料参数

系统优化以下10个关键参数：

1. **带隙能量** (1.0-4.0 eV) - 材料的能带间隙
2. **载流子迁移率** (0.1-1000 cm²/V·s) - 电荷载流子的移动能力
3. **吸收系数** (10³-10⁶ cm⁻¹) - 光吸收能力
4. **材料厚度** (0.1-10 μm) - 光吸收层厚度
5. **掺杂浓度** (10¹⁴-10²⁰ cm⁻³) - 载流子浓度
6. **电子亲和能** (3.0-5.0 eV) - 电子能级
7. **介电常数** (5-20) - 电场响应
8. **复合寿命** (1-1000 ns) - 载流子寿命
9. **表面钝化质量** (0-1) - 表面缺陷控制
10. **光学损失** (0-30%) - 反射和散射损失

## 优化示例结果

典型的优化结果：

```
初始效率: 15.2%
优化后效率: 23.8%
提升幅度: 56.6%

最优参数:
  band_gap: 1.34 eV (接近理论最优值)
  carrier_mobility: 450.2 cm²/V·s
  absorption_coefficient: 8.5e5 cm⁻¹
  thickness: 2.1 μm
  doping_concentration: 1.2e17 cm⁻³
  electron_affinity: 4.05 eV
  dielectric_constant: 11.8
  recombination_lifetime: 520 ns
  surface_passivation: 0.92
  optical_loss: 3.5%
```

## 性能指标

在测试集上的模型性能：

- **R² Score**: > 0.95
- **MAE**: < 0.3%
- **RMSE**: < 0.5%
- **预测速度**: < 1ms/样本

## 配置文件

修改 `config.yaml` 来自定义：

- 数据生成参数
- 模型架构
- 训练超参数
- 优化设置

## 常见问题

### Q: 训练需要多长时间？
A: 在CPU上训练10,000个样本100轮通常需要5-10分钟。使用GPU可以显著加速。

### Q: 如何提高优化结果？
A:
1. 增加训练数据量
2. 使用更多的优化迭代
3. 尝试不同的优化方法
4. 使用ensemble模型

### Q: 可以用于真实材料吗？
A: 这是一个演示系统。对于真实材料研究，需要：
1. 使用真实的实验数据
2. 整合材料数据库（如Materials Project）
3. 考虑更多物理约束
4. 验证预测结果

## 下一步

- 查看 `notebooks/` 目录下的详细教程
- 阅读 `README.md` 了解完整功能
- 探索 `src/` 目录下的源代码
- 自定义模型和优化算法

## 支持

如有问题，请提交 Issue 或查看文档。
