"""
梯度优化器
使用梯度下降方法优化材料参数
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class OptimizationResult:
    """优化结果"""
    best_params: np.ndarray
    best_efficiency: float
    history: Dict[str, List]
    n_iterations: int
    success: bool


class GradientOptimizer:
    """梯度优化器"""

    def __init__(
        self,
        model: nn.Module,
        param_bounds: Dict[str, Tuple[float, float]],
        device: Optional[str] = None
    ):
        """
        初始化梯度优化器

        Args:
            model: 训练好的预测模型
            param_bounds: 参数边界 {param_name: (min, max)}
            device: 设备
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

        self.param_bounds = param_bounds
        self.param_names = list(param_bounds.keys())
        self.n_params = len(param_bounds)

        # 提取边界
        self.lower_bounds = np.array([param_bounds[p][0] for p in self.param_names])
        self.upper_bounds = np.array([param_bounds[p][1] for p in self.param_names])

    def _normalize_params(self, params: np.ndarray) -> np.ndarray:
        """归一化参数到[0, 1]"""
        return (params - self.lower_bounds) / (self.upper_bounds - self.lower_bounds)

    def _denormalize_params(self, params_norm: np.ndarray) -> np.ndarray:
        """反归一化参数"""
        return params_norm * (self.upper_bounds - self.lower_bounds) + self.lower_bounds

    def _clip_params(self, params: np.ndarray) -> np.ndarray:
        """裁剪参数到边界范围内"""
        return np.clip(params, self.lower_bounds, self.upper_bounds)

    def predict_efficiency(self, params: np.ndarray) -> float:
        """
        预测效率

        Args:
            params: 材料参数

        Returns:
            预测的效率
        """
        params_tensor = torch.FloatTensor(params).unsqueeze(0).to(self.device)

        with torch.no_grad():
            efficiency = self.model(params_tensor).item()

        return efficiency

    def optimize(
        self,
        initial_params: Optional[np.ndarray] = None,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        momentum: float = 0.9,
        tolerance: float = 1e-6,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        使用梯度下降优化材料参数

        Args:
            initial_params: 初始参数 (None则随机初始化)
            learning_rate: 学习率
            n_iterations: 最大迭代次数
            momentum: 动量系数
            tolerance: 收敛容差
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        # 初始化参数
        if initial_params is None:
            initial_params = np.random.uniform(
                self.lower_bounds,
                self.upper_bounds,
                size=self.n_params
            )

        # 转换为PyTorch张量并启用梯度
        params = torch.FloatTensor(initial_params).to(self.device)
        params.requires_grad = True

        # 优化器
        optimizer = torch.optim.SGD([params], lr=learning_rate, momentum=momentum)

        # 历史记录
        history = {
            'efficiency': [],
            'params': [],
            'gradients': []
        }

        best_efficiency = -float('inf')
        best_params = initial_params.copy()

        # 优化循环
        for iteration in range(n_iterations):
            optimizer.zero_grad()

            # 前向传播 (负号因为我们要最大化效率)
            efficiency = self.model(params.unsqueeze(0)).squeeze()
            loss = -efficiency

            # 反向传播
            loss.backward()

            # 记录梯度
            grad_norm = params.grad.norm().item()

            # 更新参数
            optimizer.step()

            # 裁剪参数到边界
            with torch.no_grad():
                params.clamp_(
                    torch.FloatTensor(self.lower_bounds).to(self.device),
                    torch.FloatTensor(self.upper_bounds).to(self.device)
                )

            # 记录历史
            current_efficiency = efficiency.item()
            current_params = params.detach().cpu().numpy()

            history['efficiency'].append(current_efficiency)
            history['params'].append(current_params.copy())
            history['gradients'].append(grad_norm)

            # 更新最佳结果
            if current_efficiency > best_efficiency:
                best_efficiency = current_efficiency
                best_params = current_params.copy()

            # 打印进度
            if verbose and (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{n_iterations}: "
                      f"Efficiency = {current_efficiency:.4f}, "
                      f"Best = {best_efficiency:.4f}, "
                      f"Grad Norm = {grad_norm:.6f}")

            # 检查收敛
            if grad_norm < tolerance:
                if verbose:
                    print(f"\n收敛于迭代 {iteration + 1}")
                break

        result = OptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            history=history,
            n_iterations=iteration + 1,
            success=True
        )

        if verbose:
            print(f"\n优化完成!")
            print(f"最佳效率: {best_efficiency:.4f}%")
            self._print_best_params(best_params)

        return result

    def multi_start_optimize(
        self,
        n_starts: int = 10,
        learning_rate: float = 0.01,
        n_iterations: int = 500,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        多起点优化 (避免局部最优)

        Args:
            n_starts: 起点数量
            learning_rate: 学习率
            n_iterations: 每次优化的迭代次数
            verbose: 是否打印进度

        Returns:
            最佳优化结果
        """
        if verbose:
            print(f"开始多起点优化 ({n_starts} 个起点)...")

        all_results = []

        for i in range(n_starts):
            if verbose:
                print(f"\n起点 {i + 1}/{n_starts}:")

            result = self.optimize(
                initial_params=None,
                learning_rate=learning_rate,
                n_iterations=n_iterations,
                verbose=False
            )

            all_results.append(result)

            if verbose:
                print(f"  效率: {result.best_efficiency:.4f}%")

        # 选择最佳结果
        best_result = max(all_results, key=lambda r: r.best_efficiency)

        if verbose:
            print(f"\n多起点优化完成!")
            print(f"最佳效率: {best_result.best_efficiency:.4f}%")
            self._print_best_params(best_result.best_params)

        return best_result

    def _print_best_params(self, params: np.ndarray):
        """打印最佳参数"""
        print("\n最佳参数:")
        for name, value in zip(self.param_names, params):
            print(f"  {name}: {value:.4f}")


class AdamOptimizer(GradientOptimizer):
    """使用Adam优化器的版本"""

    def optimize(
        self,
        initial_params: Optional[np.ndarray] = None,
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        betas: Tuple[float, float] = (0.9, 0.999),
        tolerance: float = 1e-6,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        使用Adam优化材料参数

        Args:
            initial_params: 初始参数
            learning_rate: 学习率
            n_iterations: 最大迭代次数
            betas: Adam的beta参数
            tolerance: 收敛容差
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        # 初始化参数
        if initial_params is None:
            initial_params = np.random.uniform(
                self.lower_bounds,
                self.upper_bounds,
                size=self.n_params
            )

        # 转换为PyTorch张量
        params = torch.FloatTensor(initial_params).to(self.device)
        params.requires_grad = True

        # Adam优化器
        optimizer = torch.optim.Adam([params], lr=learning_rate, betas=betas)

        # 历史记录
        history = {
            'efficiency': [],
            'params': [],
            'gradients': []
        }

        best_efficiency = -float('inf')
        best_params = initial_params.copy()

        # 优化循环
        for iteration in range(n_iterations):
            optimizer.zero_grad()

            # 前向传播
            efficiency = self.model(params.unsqueeze(0)).squeeze()
            loss = -efficiency

            # 反向传播
            loss.backward()

            # 记录梯度
            grad_norm = params.grad.norm().item()

            # 更新参数
            optimizer.step()

            # 裁剪参数
            with torch.no_grad():
                params.clamp_(
                    torch.FloatTensor(self.lower_bounds).to(self.device),
                    torch.FloatTensor(self.upper_bounds).to(self.device)
                )

            # 记录历史
            current_efficiency = efficiency.item()
            current_params = params.detach().cpu().numpy()

            history['efficiency'].append(current_efficiency)
            history['params'].append(current_params.copy())
            history['gradients'].append(grad_norm)

            # 更新最佳结果
            if current_efficiency > best_efficiency:
                best_efficiency = current_efficiency
                best_params = current_params.copy()

            # 打印进度
            if verbose and (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{n_iterations}: "
                      f"Efficiency = {current_efficiency:.4f}, "
                      f"Best = {best_efficiency:.4f}")

            # 检查收敛
            if grad_norm < tolerance:
                if verbose:
                    print(f"\n收敛于迭代 {iteration + 1}")
                break

        result = OptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            history=history,
            n_iterations=iteration + 1,
            success=True
        )

        return result


if __name__ == '__main__':
    # 测试优化器
    from src.models.mlp import EfficiencyPredictor

    # 创建模型
    model = EfficiencyPredictor(input_dim=10)

    # 参数边界
    param_bounds = {
        'band_gap': (1.0, 4.0),
        'carrier_mobility': (0.1, 1000.0),
        'absorption_coefficient': (1000.0, 1000000.0),
        'thickness': (0.1, 10.0),
        'doping_concentration': (1e14, 1e20),
        'electron_affinity': (3.0, 5.0),
        'dielectric_constant': (5.0, 20.0),
        'recombination_lifetime': (1.0, 1000.0),
        'surface_passivation': (0.0, 1.0),
        'optical_loss': (0.0, 30.0)
    }

    # 创建优化器
    optimizer = GradientOptimizer(model, param_bounds)

    # 优化
    result = optimizer.optimize(n_iterations=500, verbose=True)

    print(f"\n优化结果:")
    print(f"最佳效率: {result.best_efficiency:.4f}%")
