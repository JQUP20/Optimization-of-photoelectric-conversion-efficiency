"""深度学习模型模块"""

from .mlp import EfficiencyPredictor, AdvancedMLP
from .cnn import CNN1DPredictor
from .attention import AttentionPredictor

__all__ = [
    'EfficiencyPredictor',
    'AdvancedMLP',
    'CNN1DPredictor',
    'AttentionPredictor'
]
