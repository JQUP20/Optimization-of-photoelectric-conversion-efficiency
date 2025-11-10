"""
多层感知机 (MLP) 模型
用于预测太阳能电池材料的光电转换效率
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class EfficiencyPredictor(nn.Module):
    """基础效率预测器 - 多层感知机"""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dims: List[int] = [128, 64, 32],
        output_dim: int = 1,
        dropout: float = 0.2,
        activation: str = 'relu',
        batch_norm: bool = True
    ):
        """
        初始化MLP模型

        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度
            dropout: Dropout比例
            activation: 激活函数 ('relu', 'leaky_relu', 'elu', 'gelu')
            batch_norm: 是否使用批归一化
        """
        super(EfficiencyPredictor, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout = dropout
        self.activation_name = activation
        self.use_batch_norm = batch_norm

        # 选择激活函数
        self.activation = self._get_activation(activation)

        # 构建网络层
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # 线性层
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # 批归一化
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # 激活函数
            layers.append(self.activation)

            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        self.hidden_layers = nn.Sequential(*layers)

        # 输出层
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        activations = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.2),
            'elu': nn.ELU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid()
        }
        return activations.get(activation, nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            预测的效率 (batch_size, output_dim)
        """
        x = self.hidden_layers(x)
        x = self.output_layer(x)
        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class AdvancedMLP(nn.Module):
    """高级MLP模型 - 带残差连接和注意力机制"""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dims: List[int] = [256, 128, 64, 32],
        output_dim: int = 1,
        dropout: float = 0.3,
        use_residual: bool = True,
        use_attention: bool = True
    ):
        """
        初始化高级MLP模型

        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度
            dropout: Dropout比例
            use_residual: 是否使用残差连接
            use_attention: 是否使用特征注意力
        """
        super(AdvancedMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.use_residual = use_residual
        self.use_attention = use_attention

        # 输入投影层
        self.input_proj = nn.Linear(input_dim, hidden_dims[0])
        self.input_bn = nn.BatchNorm1d(hidden_dims[0])

        # 特征注意力
        if use_attention:
            self.feature_attention = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.Tanh(),
                nn.Linear(input_dim, input_dim),
                nn.Sigmoid()
            )

        # 隐藏层
        self.hidden_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i in range(len(hidden_dims) - 1):
            self.hidden_layers.append(
                nn.Linear(hidden_dims[i], hidden_dims[i + 1])
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            self.dropouts.append(nn.Dropout(dropout))

        # 残差连接投影 (如果维度不匹配)
        if use_residual:
            self.residual_projs = nn.ModuleList()
            for i in range(len(hidden_dims) - 1):
                if hidden_dims[i] != hidden_dims[i + 1]:
                    self.residual_projs.append(
                        nn.Linear(hidden_dims[i], hidden_dims[i + 1])
                    )
                else:
                    self.residual_projs.append(nn.Identity())

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dims[-1] // 2, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            预测的效率 (batch_size, output_dim)
        """
        # 特征注意力
        if self.use_attention:
            attention_weights = self.feature_attention(x)
            x = x * attention_weights

        # 输入投影
        x = F.relu(self.input_bn(self.input_proj(x)))

        # 隐藏层 (带残差连接)
        for i, (layer, bn, dropout) in enumerate(
            zip(self.hidden_layers, self.batch_norms, self.dropouts)
        ):
            identity = x

            x = layer(x)
            x = bn(x)
            x = F.relu(x)
            x = dropout(x)

            # 残差连接
            if self.use_residual:
                identity = self.residual_projs[i](identity)
                x = x + identity

        # 输出层
        x = self.output_layer(x)

        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class EnsemblePredictor(nn.Module):
    """集成预测器 - 多个模型的集成"""

    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        """
        初始化集成预测器

        Args:
            models: 模型列表
            weights: 模型权重 (如果为None则使用均等权重)
        """
        super(EnsemblePredictor, self).__init__()

        self.models = nn.ModuleList(models)

        if weights is None:
            weights = [1.0 / len(models)] * len(models)

        self.weights = torch.tensor(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - 加权平均所有模型的预测

        Args:
            x: 输入张量

        Returns:
            集成预测结果
        """
        predictions = []

        for model in self.models:
            pred = model(x)
            predictions.append(pred)

        # 堆叠并加权平均
        predictions = torch.stack(predictions, dim=0)  # (n_models, batch_size, output_dim)
        weights = self.weights.view(-1, 1, 1).to(x.device)

        ensemble_pred = (predictions * weights).sum(dim=0)

        return ensemble_pred

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


if __name__ == '__main__':
    # 测试模型
    batch_size = 32
    input_dim = 10

    # 创建随机输入
    x = torch.randn(batch_size, input_dim)

    # 测试基础MLP
    print("测试基础MLP:")
    model1 = EfficiencyPredictor(input_dim=input_dim)
    output1 = model1(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output1.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model1.parameters())}")

    # 测试高级MLP
    print("\n测试高级MLP:")
    model2 = AdvancedMLP(input_dim=input_dim)
    output2 = model2(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output2.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model2.parameters())}")

    # 测试集成模型
    print("\n测试集成模型:")
    ensemble = EnsemblePredictor([model1, model2])
    output3 = ensemble(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output3.shape}")
