"""
注意力机制模型
使用注意力机制关注关键材料特性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        初始化多头注意力

        Args:
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            dropout: Dropout比例
        """
        super(MultiHeadAttention, self).__init__()

        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.out_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Args:
            query: Query张量 (batch_size, seq_len, embed_dim)
            key: Key张量 (batch_size, seq_len, embed_dim)
            value: Value张量 (batch_size, seq_len, embed_dim)
            mask: 注意力掩码 (可选)

        Returns:
            输出张量 (batch_size, seq_len, embed_dim)
        """
        batch_size = query.size(0)

        # 线性变换
        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        # 重塑为多头格式
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # 应用注意力到values
        context = torch.matmul(attention, V)

        # 重塑回原始形状
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.embed_dim
        )

        # 输出线性变换
        output = self.out_linear(context)

        return output


class AttentionPredictor(nn.Module):
    """基于注意力机制的效率预测器"""

    def __init__(
        self,
        input_dim: int = 10,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        hidden_dim: int = 256,
        output_dim: int = 1,
        dropout: float = 0.2
    ):
        """
        初始化注意力预测器

        Args:
            input_dim: 输入特征维度
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: 注意力层数
            hidden_dim: 前馈网络隐藏维度
            output_dim: 输出维度
            dropout: Dropout比例
        """
        super(AttentionPredictor, self).__init__()

        self.input_dim = input_dim
        self.embed_dim = embed_dim

        # 输入嵌入
        self.input_embedding = nn.Linear(1, embed_dim)

        # 位置编码 (可学习)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, embed_dim))

        # 多层注意力
        self.attention_layers = nn.ModuleList([
            MultiHeadAttention(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # 前馈网络
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim)
            )
            for _ in range(num_layers)
        ])

        # 层归一化
        self.layer_norms1 = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])
        self.layer_norms2 = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(embed_dim * input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            预测的效率 (batch_size, output_dim)
        """
        batch_size = x.size(0)

        # 将每个特征视为序列中的一个token
        x = x.unsqueeze(-1)  # (batch_size, input_dim, 1)

        # 输入嵌入
        x = self.input_embedding(x)  # (batch_size, input_dim, embed_dim)

        # 添加位置编码
        x = x + self.pos_embedding

        # 注意力层
        for attn, ffn, ln1, ln2 in zip(
            self.attention_layers, self.ffn_layers,
            self.layer_norms1, self.layer_norms2
        ):
            # 自注意力
            attn_out = attn(x, x, x)
            x = ln1(x + attn_out)

            # 前馈网络
            ffn_out = ffn(x)
            x = ln2(x + ffn_out)

        # 展平并输出
        x = x.view(batch_size, -1)
        x = self.output_layer(x)

        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class FeatureAttentionPredictor(nn.Module):
    """特征注意力预测器 - 更简单的注意力机制"""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dims: list = [128, 64, 32],
        output_dim: int = 1,
        dropout: float = 0.2
    ):
        """
        初始化特征注意力预测器

        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出维度
            dropout: Dropout比例
        """
        super(FeatureAttentionPredictor, self).__init__()

        self.input_dim = input_dim

        # 特征注意力层
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.Tanh(),
            nn.Linear(input_dim * 2, input_dim),
            nn.Softmax(dim=1)
        )

        # 主网络
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.main_network = nn.Sequential(*layers)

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
        # 计算注意力权重
        attention_weights = self.attention(x)

        # 应用注意力
        x = x * attention_weights

        # 主网络
        x = self.main_network(x)

        # 输出
        x = self.output_layer(x)

        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """获取注意力权重"""
        self.eval()
        with torch.no_grad():
            return self.attention(x)


if __name__ == '__main__':
    # 测试模型
    batch_size = 32
    input_dim = 10

    # 创建随机输入
    x = torch.randn(batch_size, input_dim)

    # 测试注意力预测器
    print("测试注意力预测器:")
    model1 = AttentionPredictor(input_dim=input_dim)
    output1 = model1(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output1.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model1.parameters())}")

    # 测试特征注意力预测器
    print("\n测试特征注意力预测器:")
    model2 = FeatureAttentionPredictor(input_dim=input_dim)
    output2 = model2(x)
    attention_weights = model2.get_attention_weights(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output2.shape}")
    print(f"  注意力权重形状: {attention_weights.shape}")
    print(f"  参数数量: {sum(p.numel() for p in model2.parameters())}")
