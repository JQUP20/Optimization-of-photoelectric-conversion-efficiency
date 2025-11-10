"""
结果分析工具
提供详细的分析功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


class ResultAnalyzer:
    """结果分析器"""

    @staticmethod
    def analyze_parameter_sensitivity(
        param_values: np.ndarray,
        efficiencies: np.ndarray,
        param_name: str
    ) -> Dict:
        """
        分析参数敏感性

        Args:
            param_values: 参数值
            efficiencies: 对应的效率
            param_name: 参数名称

        Returns:
            敏感性分析结果
        """
        # 计算相关系数
        correlation = np.corrcoef(param_values, efficiencies)[0, 1]

        # 分组统计
        n_bins = 10
        bins = pd.cut(param_values, bins=n_bins)
        df = pd.DataFrame({
            'param': param_values,
            'efficiency': efficiencies,
            'bin': bins
        })

        grouped = df.groupby('bin')['efficiency'].agg(['mean', 'std', 'count'])

        return {
            'correlation': correlation,
            'grouped_stats': grouped,
            'param_name': param_name
        }

    @staticmethod
    def plot_parameter_sensitivity(
        param_values: np.ndarray,
        efficiencies: np.ndarray,
        param_name: str,
        save_path: Optional[str] = None
    ):
        """
        绘制参数敏感性图

        Args:
            param_values: 参数值
            efficiencies: 效率
            param_name: 参数名称
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 散点图
        axes[0].scatter(param_values, efficiencies, alpha=0.5, s=20)
        axes[0].set_xlabel(param_name)
        axes[0].set_ylabel('Efficiency (%)')
        axes[0].set_title(f'{param_name} vs Efficiency')
        axes[0].grid(True, alpha=0.3)

        # 相关系数
        corr = np.corrcoef(param_values, efficiencies)[0, 1]
        axes[0].text(0.05, 0.95, f'Correlation: {corr:.3f}',
                    transform=axes[0].transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 分箱平均
        n_bins = 20
        bins = pd.cut(param_values, bins=n_bins)
        df = pd.DataFrame({'param': param_values, 'eff': efficiencies, 'bin': bins})
        grouped = df.groupby('bin')['eff'].mean()

        bin_centers = [interval.mid for interval in grouped.index]
        axes[1].plot(bin_centers, grouped.values, 'o-', linewidth=2, markersize=6)
        axes[1].set_xlabel(param_name)
        axes[1].set_ylabel('Average Efficiency (%)')
        axes[1].set_title(f'Average Efficiency by {param_name}')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"敏感性分析图已保存到: {save_path}")

        plt.show()

    @staticmethod
    def compare_optimization_methods(
        results: Dict[str, Dict]
    ) -> pd.DataFrame:
        """
        对比不同优化方法

        Args:
            results: 各方法的结果

        Returns:
            对比结果DataFrame
        """
        comparison = []

        for method_name, result in results.items():
            comparison.append({
                '方法': method_name,
                '最佳效率': result['best_efficiency'],
                '迭代次数': len(result.get('efficiencies', [])),
                '收敛速度': ResultAnalyzer._calculate_convergence_rate(
                    result.get('efficiencies', [])
                ),
                '稳定性': ResultAnalyzer._calculate_stability(
                    result.get('efficiencies', [])
                )
            })

        return pd.DataFrame(comparison)

    @staticmethod
    def _calculate_convergence_rate(efficiencies: List[float]) -> float:
        """计算收敛速度"""
        if len(efficiencies) < 2:
            return 0.0

        # 计算达到90%最优值需要的迭代次数
        max_eff = max(efficiencies)
        threshold = 0.9 * max_eff

        for i, eff in enumerate(efficiencies):
            if eff >= threshold:
                return i / len(efficiencies)

        return 1.0

    @staticmethod
    def _calculate_stability(efficiencies: List[float]) -> float:
        """计算稳定性 (后半段的标准差)"""
        if len(efficiencies) < 10:
            return 0.0

        # 使用后半段数据
        second_half = efficiencies[len(efficiencies) // 2:]
        return np.std(second_half)

    @staticmethod
    def plot_correlation_matrix(
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        save_path: Optional[str] = None
    ):
        """
        绘制特征相关性矩阵

        Args:
            X: 特征矩阵
            y: 目标变量
            feature_names: 特征名称
            save_path: 保存路径
        """
        # 创建DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['efficiency'] = y

        # 计算相关性
        corr_matrix = df.corr()

        # 绘制热图
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"相关性矩阵已保存到: {save_path}")

        plt.show()

    @staticmethod
    def analyze_optimization_trajectory(
        params_history: List[np.ndarray],
        efficiencies: List[float],
        param_names: List[str]
    ) -> pd.DataFrame:
        """
        分析优化轨迹

        Args:
            params_history: 参数历史
            efficiencies: 效率历史
            param_names: 参数名称

        Returns:
            轨迹分析DataFrame
        """
        params_array = np.array(params_history)

        analysis = []
        for i, param_name in enumerate(param_names):
            param_values = params_array[:, i]

            analysis.append({
                '参数': param_name,
                '初始值': param_values[0],
                '最终值': param_values[-1],
                '变化量': param_values[-1] - param_values[0],
                '变化率': (param_values[-1] - param_values[0]) / param_values[0] * 100,
                '标准差': np.std(param_values),
                '最小值': np.min(param_values),
                '最大值': np.max(param_values)
            })

        return pd.DataFrame(analysis)

    @staticmethod
    def plot_efficiency_distribution(
        efficiencies: np.ndarray,
        title: str = "Efficiency Distribution",
        save_path: Optional[str] = None
    ):
        """
        绘制效率分布图

        Args:
            efficiencies: 效率数组
            title: 标题
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 直方图
        axes[0].hist(efficiencies, bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(efficiencies.mean(), color='r', linestyle='--',
                       linewidth=2, label=f'Mean: {efficiencies.mean():.2f}%')
        axes[0].axvline(np.median(efficiencies), color='g', linestyle='--',
                       linewidth=2, label=f'Median: {np.median(efficiencies):.2f}%')
        axes[0].set_xlabel('Efficiency (%)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(title)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 箱线图
        axes[1].boxplot(efficiencies, vert=True)
        axes[1].set_ylabel('Efficiency (%)')
        axes[1].set_title('Efficiency Box Plot')
        axes[1].grid(True, alpha=0.3)

        # 统计信息
        stats_text = f"Min: {efficiencies.min():.2f}%\n"
        stats_text += f"25%: {np.percentile(efficiencies, 25):.2f}%\n"
        stats_text += f"50%: {np.percentile(efficiencies, 50):.2f}%\n"
        stats_text += f"75%: {np.percentile(efficiencies, 75):.2f}%\n"
        stats_text += f"Max: {efficiencies.max():.2f}%\n"
        stats_text += f"Std: {efficiencies.std():.2f}%"

        axes[1].text(1.15, 0.5, stats_text,
                    transform=axes[1].transAxes,
                    verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分布图已保存到: {save_path}")

        plt.show()


if __name__ == '__main__':
    # 测试分析工具
    np.random.seed(42)

    # 模拟数据
    param_values = np.random.uniform(1, 4, 200)
    efficiencies = 20 - 5 * np.abs(param_values - 1.34) + np.random.normal(0, 2, 200)

    analyzer = ResultAnalyzer()

    # 敏感性分析
    result = analyzer.analyze_parameter_sensitivity(
        param_values, efficiencies, 'Band Gap'
    )
    print("敏感性分析结果:")
    print(f"相关系数: {result['correlation']:.3f}")

    # 绘制敏感性图
    analyzer.plot_parameter_sensitivity(param_values, efficiencies, 'Band Gap')

    # 效率分布
    analyzer.plot_efficiency_distribution(efficiencies)
