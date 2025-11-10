"""
贝叶斯优化器
使用贝叶斯优化方法高效探索参数空间
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from scipy.stats import norm
from scipy.optimize import minimize


@dataclass
class BayesianOptimizationResult:
    """贝叶斯优化结果"""
    best_params: np.ndarray
    best_efficiency: float
    all_params: List[np.ndarray]
    all_efficiencies: List[float]
    n_trials: int
    success: bool


class BayesianOptimizer:
    """贝叶斯优化器"""

    def __init__(
        self,
        model: nn.Module,
        param_bounds: Dict[str, Tuple[float, float]],
        device: Optional[str] = None
    ):
        """
        初始化贝叶斯优化器

        Args:
            model: 训练好的预测模型
            param_bounds: 参数边界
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

        # 边界
        self.lower_bounds = np.array([param_bounds[p][0] for p in self.param_names])
        self.upper_bounds = np.array([param_bounds[p][1] for p in self.param_names])

        # 观测历史
        self.X_observed = []
        self.y_observed = []

    def predict_efficiency(self, params: np.ndarray) -> float:
        """预测效率"""
        params_tensor = torch.FloatTensor(params).unsqueeze(0).to(self.device)

        with torch.no_grad():
            efficiency = self.model(params_tensor).item()

        return efficiency

    def _acquisition_function(
        self,
        params: np.ndarray,
        xi: float = 0.01,
        method: str = 'ei'
    ) -> float:
        """
        采集函数

        Args:
            params: 参数
            xi: 探索参数
            method: 采集函数类型 ('ei', 'ucb', 'poi')

        Returns:
            采集值
        """
        if len(self.y_observed) == 0:
            return 0.0

        # 简化版高斯过程 - 使用局部观测
        X_obs = np.array(self.X_observed)
        y_obs = np.array(self.y_observed)

        # 计算距离权重
        distances = np.linalg.norm(X_obs - params, axis=1)
        weights = np.exp(-distances / distances.std() if distances.std() > 0 else 1.0)
        weights = weights / weights.sum()

        # 预测均值和方差
        mu = np.sum(weights * y_obs)
        var = np.sum(weights * (y_obs - mu) ** 2) + 1e-6
        sigma = np.sqrt(var)

        # 最佳观测值
        f_best = np.max(y_obs)

        if method == 'ei':
            # Expected Improvement
            z = (mu - f_best - xi) / sigma
            ei = (mu - f_best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
            return ei

        elif method == 'ucb':
            # Upper Confidence Bound
            kappa = 2.0
            return mu + kappa * sigma

        elif method == 'poi':
            # Probability of Improvement
            z = (mu - f_best - xi) / sigma
            return norm.cdf(z)

        return 0.0

    def _propose_location(
        self,
        acquisition_method: str = 'ei',
        n_restarts: int = 10
    ) -> np.ndarray:
        """
        提议下一个采样位置

        Args:
            acquisition_method: 采集函数类型
            n_restarts: 优化重启次数

        Returns:
            提议的参数
        """
        best_x = None
        best_acquisition = -float('inf')

        # 多次随机重启优化
        for _ in range(n_restarts):
            # 随机初始点
            x0 = np.random.uniform(self.lower_bounds, self.upper_bounds)

            # 最小化负采集函数
            def objective(x):
                return -self._acquisition_function(x, method=acquisition_method)

            # 优化
            result = minimize(
                objective,
                x0,
                method='L-BFGS-B',
                bounds=list(zip(self.lower_bounds, self.upper_bounds))
            )

            # 更新最佳位置
            if -result.fun > best_acquisition:
                best_acquisition = -result.fun
                best_x = result.x

        return best_x

    def optimize(
        self,
        n_trials: int = 100,
        n_initial: int = 10,
        acquisition_method: str = 'ei',
        verbose: bool = True
    ) -> BayesianOptimizationResult:
        """
        执行贝叶斯优化

        Args:
            n_trials: 总试验次数
            n_initial: 初始随机采样数
            acquisition_method: 采集函数类型
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        if verbose:
            print(f"开始贝叶斯优化 ({n_trials} 次试验)...")

        # 初始随机采样
        for i in range(n_initial):
            params = np.random.uniform(self.lower_bounds, self.upper_bounds)
            efficiency = self.predict_efficiency(params)

            self.X_observed.append(params)
            self.y_observed.append(efficiency)

            if verbose:
                print(f"初始采样 {i + 1}/{n_initial}: 效率 = {efficiency:.4f}%")

        # 贝叶斯优化循环
        for trial in range(n_initial, n_trials):
            # 提议新位置
            params = self._propose_location(acquisition_method=acquisition_method)

            # 评估
            efficiency = self.predict_efficiency(params)

            # 记录观测
            self.X_observed.append(params)
            self.y_observed.append(efficiency)

            # 打印进度
            if verbose and (trial + 1) % 10 == 0:
                best_eff = max(self.y_observed)
                print(f"试验 {trial + 1}/{n_trials}: "
                      f"当前效率 = {efficiency:.4f}%, "
                      f"最佳效率 = {best_eff:.4f}%")

        # 找到最佳结果
        best_idx = np.argmax(self.y_observed)
        best_params = self.X_observed[best_idx]
        best_efficiency = self.y_observed[best_idx]

        result = BayesianOptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            all_params=self.X_observed.copy(),
            all_efficiencies=self.y_observed.copy(),
            n_trials=n_trials,
            success=True
        )

        if verbose:
            print(f"\n贝叶斯优化完成!")
            print(f"最佳效率: {best_efficiency:.4f}%")
            self._print_best_params(best_params)

        return result

    def _print_best_params(self, params: np.ndarray):
        """打印最佳参数"""
        print("\n最佳参数:")
        for name, value in zip(self.param_names, params):
            print(f"  {name}: {value:.4f}")


class SimpleBayesianOptimizer:
    """简化版贝叶斯优化器 (不依赖复杂库)"""

    def __init__(
        self,
        model: nn.Module,
        param_bounds: Dict[str, Tuple[float, float]],
        device: Optional[str] = None
    ):
        """初始化"""
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

        self.param_bounds = param_bounds
        self.param_names = list(param_bounds.keys())
        self.n_params = len(param_bounds)

        self.lower_bounds = np.array([param_bounds[p][0] for p in self.param_names])
        self.upper_bounds = np.array([param_bounds[p][1] for p in self.param_names])

        self.X_observed = []
        self.y_observed = []

    def predict_efficiency(self, params: np.ndarray) -> float:
        """预测效率"""
        params_tensor = torch.FloatTensor(params).unsqueeze(0).to(self.device)

        with torch.no_grad():
            efficiency = self.model(params_tensor).item()

        return efficiency

    def optimize(
        self,
        n_trials: int = 100,
        n_candidates: int = 1000,
        verbose: bool = True
    ) -> BayesianOptimizationResult:
        """
        简化的贝叶斯优化 (随机采样候选)

        Args:
            n_trials: 试验次数
            n_candidates: 每次迭代的候选数量
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        if verbose:
            print(f"开始简化贝叶斯优化 ({n_trials} 次试验)...")

        for trial in range(n_trials):
            if trial == 0:
                # 第一次随机采样
                params = np.random.uniform(self.lower_bounds, self.upper_bounds)
            else:
                # 生成候选点
                candidates = np.random.uniform(
                    self.lower_bounds,
                    self.upper_bounds,
                    size=(n_candidates, self.n_params)
                )

                # 计算UCB分数
                scores = []
                for candidate in candidates:
                    # 计算与已观测点的距离
                    if len(self.X_observed) > 0:
                        X_obs = np.array(self.X_observed)
                        y_obs = np.array(self.y_observed)

                        distances = np.linalg.norm(X_obs - candidate, axis=1)
                        k = 5  # 使用最近的k个点
                        nearest_idx = np.argsort(distances)[:min(k, len(distances))]

                        # 局部均值和不确定性
                        local_mean = y_obs[nearest_idx].mean()
                        local_std = y_obs[nearest_idx].std() + 1e-6

                        # 距离不确定性
                        min_distance = distances.min()
                        exploration_bonus = min_distance

                        # UCB分数
                        score = local_mean + 2.0 * local_std + 0.1 * exploration_bonus
                    else:
                        score = np.random.rand()

                    scores.append(score)

                # 选择最佳候选
                best_candidate_idx = np.argmax(scores)
                params = candidates[best_candidate_idx]

            # 评估
            efficiency = self.predict_efficiency(params)

            # 记录
            self.X_observed.append(params)
            self.y_observed.append(efficiency)

            # 打印进度
            if verbose and (trial + 1) % 10 == 0:
                best_eff = max(self.y_observed)
                print(f"试验 {trial + 1}/{n_trials}: "
                      f"当前效率 = {efficiency:.4f}%, "
                      f"最佳效率 = {best_eff:.4f}%")

        # 最佳结果
        best_idx = np.argmax(self.y_observed)
        best_params = self.X_observed[best_idx]
        best_efficiency = self.y_observed[best_idx]

        result = BayesianOptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            all_params=self.X_observed.copy(),
            all_efficiencies=self.y_observed.copy(),
            n_trials=n_trials,
            success=True
        )

        if verbose:
            print(f"\n优化完成!")
            print(f"最佳效率: {best_efficiency:.4f}%")

        return result


if __name__ == '__main__':
    # 测试
    from src.models.mlp import EfficiencyPredictor

    model = EfficiencyPredictor(input_dim=10)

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

    optimizer = SimpleBayesianOptimizer(model, param_bounds)
    result = optimizer.optimize(n_trials=50, verbose=True)
