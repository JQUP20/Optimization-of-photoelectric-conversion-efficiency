"""
遗传算法优化器
使用遗传算法进行全局搜索
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class GeneticOptimizationResult:
    """遗传优化结果"""
    best_params: np.ndarray
    best_efficiency: float
    population_history: List[np.ndarray]
    fitness_history: List[float]
    n_generations: int
    success: bool


class GeneticOptimizer:
    """遗传算法优化器"""

    def __init__(
        self,
        model: nn.Module,
        param_bounds: Dict[str, Tuple[float, float]],
        device: Optional[str] = None
    ):
        """
        初始化遗传算法优化器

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

    def predict_efficiency(self, params: np.ndarray) -> float:
        """预测效率"""
        if len(params.shape) == 1:
            params = params.reshape(1, -1)

        params_tensor = torch.FloatTensor(params).to(self.device)

        with torch.no_grad():
            efficiency = self.model(params_tensor).squeeze()

        if efficiency.dim() == 0:
            return efficiency.item()
        else:
            return efficiency.cpu().numpy()

    def _initialize_population(self, population_size: int) -> np.ndarray:
        """
        初始化种群

        Args:
            population_size: 种群大小

        Returns:
            初始种群
        """
        population = np.random.uniform(
            self.lower_bounds,
            self.upper_bounds,
            size=(population_size, self.n_params)
        )
        return population

    def _evaluate_fitness(self, population: np.ndarray) -> np.ndarray:
        """
        评估适应度

        Args:
            population: 种群

        Returns:
            适应度数组
        """
        fitness = []
        for individual in population:
            eff = self.predict_efficiency(individual)
            fitness.append(eff)

        return np.array(fitness)

    def _selection(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        n_parents: int,
        method: str = 'tournament'
    ) -> np.ndarray:
        """
        选择操作

        Args:
            population: 种群
            fitness: 适应度
            n_parents: 父代数量
            method: 选择方法

        Returns:
            选中的父代
        """
        if method == 'tournament':
            # 锦标赛选择
            parents = []
            for _ in range(n_parents):
                # 随机选择几个个体
                tournament_size = 3
                tournament_idx = np.random.choice(
                    len(population),
                    size=tournament_size,
                    replace=False
                )
                # 选择最优个体
                winner_idx = tournament_idx[np.argmax(fitness[tournament_idx])]
                parents.append(population[winner_idx])

            return np.array(parents)

        elif method == 'roulette':
            # 轮盘赌选择
            # 归一化适应度
            fitness_normalized = fitness - fitness.min() + 1e-6
            probabilities = fitness_normalized / fitness_normalized.sum()

            # 选择父代
            parent_indices = np.random.choice(
                len(population),
                size=n_parents,
                p=probabilities,
                replace=True
            )

            return population[parent_indices]

        return population[:n_parents]

    def _crossover(
        self,
        parents: np.ndarray,
        n_offspring: int,
        crossover_rate: float = 0.8
    ) -> np.ndarray:
        """
        交叉操作

        Args:
            parents: 父代
            n_offspring: 子代数量
            crossover_rate: 交叉率

        Returns:
            子代
        """
        offspring = []

        for _ in range(n_offspring):
            if np.random.rand() < crossover_rate:
                # 随机选择两个父代
                parent1, parent2 = parents[np.random.choice(len(parents), 2, replace=False)]

                # 单点交叉
                crossover_point = np.random.randint(1, self.n_params)
                child = np.concatenate([
                    parent1[:crossover_point],
                    parent2[crossover_point:]
                ])

                # 或者使用混合交叉
                # alpha = np.random.rand(self.n_params)
                # child = alpha * parent1 + (1 - alpha) * parent2

            else:
                # 不交叉，直接复制
                child = parents[np.random.choice(len(parents))].copy()

            offspring.append(child)

        return np.array(offspring)

    def _mutation(
        self,
        offspring: np.ndarray,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.1
    ) -> np.ndarray:
        """
        变异操作

        Args:
            offspring: 子代
            mutation_rate: 变异率
            mutation_scale: 变异尺度

        Returns:
            变异后的子代
        """
        for i in range(len(offspring)):
            for j in range(self.n_params):
                if np.random.rand() < mutation_rate:
                    # 高斯变异
                    mutation = np.random.normal(0, mutation_scale)
                    param_range = self.upper_bounds[j] - self.lower_bounds[j]
                    offspring[i, j] += mutation * param_range

                    # 裁剪到边界
                    offspring[i, j] = np.clip(
                        offspring[i, j],
                        self.lower_bounds[j],
                        self.upper_bounds[j]
                    )

        return offspring

    def optimize(
        self,
        population_size: int = 50,
        n_generations: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.1,
        elite_size: int = 2,
        verbose: bool = True
    ) -> GeneticOptimizationResult:
        """
        执行遗传算法优化

        Args:
            population_size: 种群大小
            n_generations: 代数
            crossover_rate: 交叉率
            mutation_rate: 变异率
            mutation_scale: 变异尺度
            elite_size: 精英个体数量
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        if verbose:
            print(f"开始遗传算法优化 ({n_generations} 代, 种群大小 {population_size})...")

        # 初始化种群
        population = self._initialize_population(population_size)
        fitness = self._evaluate_fitness(population)

        # 历史记录
        best_fitness_history = []
        avg_fitness_history = []
        population_history = []

        # 进化循环
        for generation in range(n_generations):
            # 记录历史
            best_fitness_history.append(np.max(fitness))
            avg_fitness_history.append(np.mean(fitness))
            population_history.append(population.copy())

            # 选择
            n_parents = population_size // 2
            parents = self._selection(population, fitness, n_parents, method='tournament')

            # 交叉
            n_offspring = population_size - elite_size
            offspring = self._crossover(parents, n_offspring, crossover_rate)

            # 变异
            offspring = self._mutation(offspring, mutation_rate, mutation_scale)

            # 评估子代适应度
            offspring_fitness = self._evaluate_fitness(offspring)

            # 精英保留
            elite_indices = np.argsort(fitness)[-elite_size:]
            elite_population = population[elite_indices]
            elite_fitness = fitness[elite_indices]

            # 组合新种群
            population = np.vstack([elite_population, offspring])
            fitness = np.concatenate([elite_fitness, offspring_fitness])

            # 打印进度
            if verbose and (generation + 1) % 10 == 0:
                print(f"代数 {generation + 1}/{n_generations}: "
                      f"最佳效率 = {np.max(fitness):.4f}%, "
                      f"平均效率 = {np.mean(fitness):.4f}%")

        # 找到最佳个体
        best_idx = np.argmax(fitness)
        best_params = population[best_idx]
        best_efficiency = fitness[best_idx]

        result = GeneticOptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            population_history=population_history,
            fitness_history=best_fitness_history,
            n_generations=n_generations,
            success=True
        )

        if verbose:
            print(f"\n遗传算法优化完成!")
            print(f"最佳效率: {best_efficiency:.4f}%")
            self._print_best_params(best_params)

        return result

    def _print_best_params(self, params: np.ndarray):
        """打印最佳参数"""
        print("\n最佳参数:")
        for name, value in zip(self.param_names, params):
            print(f"  {name}: {value:.4f}")


class AdaptiveGeneticOptimizer(GeneticOptimizer):
    """自适应遗传算法优化器"""

    def optimize(
        self,
        population_size: int = 50,
        n_generations: int = 100,
        initial_mutation_rate: float = 0.2,
        final_mutation_rate: float = 0.05,
        crossover_rate: float = 0.8,
        elite_size: int = 2,
        verbose: bool = True
    ) -> GeneticOptimizationResult:
        """
        自适应遗传算法 (变异率随代数递减)

        Args:
            population_size: 种群大小
            n_generations: 代数
            initial_mutation_rate: 初始变异率
            final_mutation_rate: 最终变异率
            crossover_rate: 交叉率
            elite_size: 精英个体数量
            verbose: 是否打印进度

        Returns:
            优化结果
        """
        if verbose:
            print(f"开始自适应遗传算法优化...")

        # 初始化
        population = self._initialize_population(population_size)
        fitness = self._evaluate_fitness(population)

        # 历史记录
        best_fitness_history = []
        population_history = []

        # 进化循环
        for generation in range(n_generations):
            # 自适应变异率
            mutation_rate = initial_mutation_rate - \
                (initial_mutation_rate - final_mutation_rate) * (generation / n_generations)

            # 自适应变异尺度
            mutation_scale = 0.2 * (1 - generation / n_generations) + 0.05

            # 记录历史
            best_fitness_history.append(np.max(fitness))
            population_history.append(population.copy())

            # 选择
            n_parents = population_size // 2
            parents = self._selection(population, fitness, n_parents)

            # 交叉
            offspring = self._crossover(
                parents,
                population_size - elite_size,
                crossover_rate
            )

            # 变异
            offspring = self._mutation(offspring, mutation_rate, mutation_scale)

            # 评估
            offspring_fitness = self._evaluate_fitness(offspring)

            # 精英保留
            elite_indices = np.argsort(fitness)[-elite_size:]
            elite_population = population[elite_indices]
            elite_fitness = fitness[elite_indices]

            # 新种群
            population = np.vstack([elite_population, offspring])
            fitness = np.concatenate([elite_fitness, offspring_fitness])

            # 打印进度
            if verbose and (generation + 1) % 10 == 0:
                print(f"代数 {generation + 1}/{n_generations}: "
                      f"最佳效率 = {np.max(fitness):.4f}%, "
                      f"变异率 = {mutation_rate:.4f}")

        # 最佳结果
        best_idx = np.argmax(fitness)
        best_params = population[best_idx]
        best_efficiency = fitness[best_idx]

        result = GeneticOptimizationResult(
            best_params=best_params,
            best_efficiency=best_efficiency,
            population_history=population_history,
            fitness_history=best_fitness_history,
            n_generations=n_generations,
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

    optimizer = GeneticOptimizer(model, param_bounds)
    result = optimizer.optimize(
        population_size=30,
        n_generations=50,
        verbose=True
    )
