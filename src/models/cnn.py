"""
一维卷积神经网络 (CNN) 模型
用于从材料特性序列中提取局部模式
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class CNN1DPredictor(nn.Module):
    """一维CNN效率预测器"""

    def __init__(
        self,
        input_dim: int = 10,
        n_filters: List[int] = [64, 128, 256],
        kernel_sizes: List[int] = [3, 3, 3],
        hidden_dims: List[int] = [128, 64],
        output_dim: int = 1,
        dropout: float = 0.3
    ):
        """
        初始化1D CNN模型

        Args:
            input_dim: 输入特征维度
            n_filters: 每层的卷积核数量
            kernel_sizes: 每层的卷积核大小
            hidden_dims: 全连接层维度
            output_dim: 输出维度
            dropout: Dropout比例
        """
        super(CNN1DPredictor, self).__init__()

        self.input_dim = input_dim

        # 卷积层
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        in_channels = 1
        for n_filter, kernel_size in zip(n_filters, kernel_sizes):
            self.conv_layers.append(
                nn.Conv1d(in_channels, n_filter, kernel_size, padding=kernel_size // 2)
            )
            self.batch_norms.append(nn.BatchNorm1d(n_filter))
            in_channels = n_filter

        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # 全连接层
        fc_layers = []
        prev_dim = n_filters[-1]

        for hidden_dim in hidden_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.fc_layers = nn.Sequential(*fc_layers)

        # 输出层
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            预测的效率 (batch_size, output_dim)
        """
        # 重塑为1D卷积格式 (batch_size, 1, input_dim)
        x = x.unsqueeze(1)

        # 卷积层
        for conv, bn in zip(self.conv_layers, self.batch_norms):
            x = conv(x)
            x = bn(x)
            x = F.relu(x)

        # 全局池化
        x = self.global_pool(x)  # (batch_size, n_filters[-1], 1)
        x = x.squeeze(-1)  # (batch_size, n_filters[-1])

        # 全连接层
        x = self.fc_layers(x)

        # 输出层
        x = self.output_layer(x)

        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class MultiScaleCNN(nn.Module):
    """多尺度CNN - 使用不同大小的卷积核捕获不同尺度的特征"""

    def __init__(
        self,
        input_dim: int = 10,
        n_filters: int = 64,
        kernel_sizes: List[int] = [2, 3, 5],
        hidden_dims: List[int] = [128, 64],
        output_dim: int = 1,
        dropout: float = 0.3
    ):
        """
        初始化多尺度CNN模型

        Args:
            input_dim: 输入特征维度
            n_filters: 每个分支的卷积核数量
            kernel_sizes: 不同分支的卷积核大小
            hidden_dims: 全连接层维度
            output_dim: 输出维度
            dropout: Dropout比例
        """
        super(MultiScaleCNN, self).__init__()

        self.input_dim = input_dim

        # 多尺度卷积分支
        self.conv_branches = nn.ModuleList()
        self.bn_branches = nn.ModuleList()

        for kernel_size in kernel_sizes:
            self.conv_branches.append(
                nn.Conv1d(1, n_filters, kernel_size, padding=kernel_size // 2)
            )
            self.bn_branches.append(nn.BatchNorm1d(n_filters))

        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # 全连接层
        total_filters = n_filters * len(kernel_sizes)
        fc_layers = []
        prev_dim = total_filters

        for hidden_dim in hidden_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.fc_layers = nn.Sequential(*fc_layers)

        # 输出层
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            预测的效率 (batch_size, output_dim)
        """
        # 重塑为1D卷积格式
        x = x.unsqueeze(1)  # (batch_size, 1, input_dim)

        # 多尺度卷积
        branch_outputs = []
        for conv, bn in zip(self.conv_branches, self.bn_branches):
            branch_x = conv(x)
            branch_x = bn(branch_x)
            branch_x = F.relu(branch_x)
            branch_x = self.global_pool(branch_x)  # (batch_size, n_filters, 1)
            branch_outputs.append(branch_x)

        # 连接所有分支
        x = torch.cat(branch_outputs, dim=1)  # (batch_size, total_filters, 1)
        x = x.squeeze(-1)  # (batch_size, total_filters)

        # 全连接层
        x = self.fc_layers(x)

        # 输出层
        x = self.output_layer(x)

        return x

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

    # 测试1D CNN
    print("测试1D CNN:")
    model1 = CNN1DPredictor(input_dim=input_dim)
    output1 = model1(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output1.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model1.parameters())}")

    # 测试多尺度CNN
    print("\n测试多尺度CNN:")
    model2 = MultiScaleCNN(input_dim=input_dim)
    output2 = model2(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output2.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model2.parameters())}")
