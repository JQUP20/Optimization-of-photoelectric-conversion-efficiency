"""
绘图工具
提供训练和优化过程的可视化
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional, Tuple
import pandas as pd


# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


class TrainingPlotter:
    """训练过程可视化"""

    @staticmethod
    def plot_training_history(history: Dict, save_path: Optional[str] = None):
        """
        绘制训练历史

        Args:
            history: 训练历史字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 损失曲线
        axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # MAE曲线
        axes[0, 1].plot(history['train_mae'], label='Train MAE', linewidth=2)
        axes[0, 1].plot(history['val_mae'], label='Val MAE', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].set_title('Mean Absolute Error')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 学习率曲线
        axes[1, 0].plot(history['learning_rates'], linewidth=2, color='green')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)

        # 验证损失的最小值
        min_val_loss = min(history['val_loss'])
        min_epoch = history['val_loss'].index(min_val_loss)
        axes[1, 1].plot(history['val_loss'], linewidth=2)
        axes[1, 1].axhline(y=min_val_loss, color='r', linestyle='--',
                          label=f'Min: {min_val_loss:.4f} at epoch {min_epoch}')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Validation Loss')
        axes[1, 1].set_title('Validation Loss with Minimum')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练历史图已保存到: {save_path}")

        plt.show()

    @staticmethod
    def plot_predictions(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        绘制预测对比

        Args:
            y_true: 真实值
            y_pred: 预测值
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 散点图
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        axes[0].plot([y_true.min(), y_true.max()],
                     [y_true.min(), y_true.max()],
                     'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel('True Efficiency (%)')
        axes[0].set_ylabel('Predicted Efficiency (%)')
        axes[0].set_title('Prediction vs True Values')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 误差分布
        errors = y_true - y_pred
        axes[1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Error (True - Predicted)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'Error Distribution (Mean: {errors.mean():.4f})')
        axes[1].grid(True, alpha=0.3)

        # 残差图
        axes[2].scatter(y_pred, errors, alpha=0.5, s=20)
        axes[2].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[2].set_xlabel('Predicted Efficiency (%)')
        axes[2].set_ylabel('Residual')
        axes[2].set_title('Residual Plot')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"预测对比图已保存到: {save_path}")

        plt.show()


class OptimizationPlotter:
    """优化过程可视化"""

    @staticmethod
    def plot_optimization_progress(
        efficiencies: List[float],
        title: str = "Optimization Progress",
        save_path: Optional[str] = None
    ):
        """
        绘制优化进度

        Args:
            efficiencies: 效率历史
            title: 标题
            save_path: 保存路径
        """
        plt.figure(figsize=(12, 6))

        iterations = range(1, len(efficiencies) + 1)
        best_so_far = np.maximum.accumulate(efficiencies)

        plt.plot(iterations, efficiencies, 'o-', alpha=0.6,
                label='Current Efficiency', markersize=4)
        plt.plot(iterations, best_so_far, 'r-', linewidth=2,
                label='Best So Far')

        plt.xlabel('Iteration')
        plt.ylabel('Efficiency (%)')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"优化进度图已保存到: {save_path}")

        plt.show()

    @staticmethod
    def plot_parameter_evolution(
        params_history: List[np.ndarray],
        param_names: List[str],
        save_path: Optional[str] = None
    ):
        """
        绘制参数演化

        Args:
            params_history: 参数历史
            param_names: 参数名称
            save_path: 保存路径
        """
        n_params = len(param_names)
        n_cols = 3
        n_rows = (n_params + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_params > 1 else [axes]

        params_array = np.array(params_history)

        for i, (param_name, ax) in enumerate(zip(param_names, axes)):
            ax.plot(params_array[:, i], linewidth=2)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Value')
            ax.set_title(f'{param_name}')
            ax.grid(True, alpha=0.3)

        # 隐藏多余的子图
        for i in range(n_params, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"参数演化图已保存到: {save_path}")

        plt.show()

    @staticmethod
    def plot_genetic_algorithm_progress(
        fitness_history: List[float],
        save_path: Optional[str] = None
    ):
        """
        绘制遗传算法进度

        Args:
            fitness_history: 适应度历史
            save_path: 保存路径
        """
        plt.figure(figsize=(12, 6))

        generations = range(1, len(fitness_history) + 1)
        plt.plot(generations, fitness_history, 'b-o', linewidth=2, markersize=6)

        plt.xlabel('Generation')
        plt.ylabel('Best Fitness (Efficiency %)')
        plt.title('Genetic Algorithm Optimization Progress')
        plt.grid(True, alpha=0.3)

        # 标注最佳值
        max_fitness = max(fitness_history)
        max_gen = fitness_history.index(max_fitness) + 1
        plt.annotate(f'Best: {max_fitness:.4f}%\nGen: {max_gen}',
                    xy=(max_gen, max_fitness),
                    xytext=(max_gen + 5, max_fitness - 1),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10,
                    color='red')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"遗传算法进度图已保存到: {save_path}")

        plt.show()

    @staticmethod
    def plot_comparison(
        results: Dict[str, Dict],
        save_path: Optional[str] = None
    ):
        """
        对比不同优化方法

        Args:
            results: 结果字典 {method_name: {efficiencies: [...], ...}}
            save_path: 保存路径
        """
        plt.figure(figsize=(14, 6))

        for method_name, result in results.items():
            efficiencies = result['efficiencies']
            iterations = range(1, len(efficiencies) + 1)
            best_so_far = np.maximum.accumulate(efficiencies)
            plt.plot(iterations, best_so_far, linewidth=2,
                    label=f'{method_name} (Max: {max(efficiencies):.4f}%)')

        plt.xlabel('Iteration')
        plt.ylabel('Best Efficiency (%)')
        plt.title('Optimization Methods Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"对比图已保存到: {save_path}")

        plt.show()


if __name__ == '__main__':
    # 测试绘图工具
    # 模拟训练历史
    history = {
        'train_loss': np.exp(-np.linspace(0, 3, 100)) + np.random.rand(100) * 0.1,
        'val_loss': np.exp(-np.linspace(0, 2.5, 100)) + np.random.rand(100) * 0.15,
        'train_mae': np.exp(-np.linspace(0, 2.5, 100)) + np.random.rand(100) * 0.1,
        'val_mae': np.exp(-np.linspace(0, 2, 100)) + np.random.rand(100) * 0.15,
        'learning_rates': [0.001 * (0.95 ** i) for i in range(100)]
    }

    plotter = TrainingPlotter()
    plotter.plot_training_history(history)

    # 模拟预测
    y_true = np.random.uniform(10, 25, 200)
    y_pred = y_true + np.random.normal(0, 1, 200)
    plotter.plot_predictions(y_true, y_pred)
