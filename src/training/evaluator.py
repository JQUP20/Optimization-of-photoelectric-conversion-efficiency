"""
模型评估器
提供完整的模型评估指标和分析
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, model: nn.Module, device: Optional[str] = None):
        """
        初始化评估器

        Args:
            model: 要评估的模型
            device: 设备 ('cuda' 或 'cpu', None自动选择)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

    def predict(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """
        批量预测

        Args:
            X: 输入特征
            batch_size: 批次大小

        Returns:
            预测结果
        """
        predictions = []
        n_samples = len(X)

        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_x = torch.FloatTensor(X[i:i + batch_size]).to(self.device)
                outputs = self.model(batch_x).squeeze()
                predictions.append(outputs.cpu().numpy())

        return np.concatenate(predictions)

    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        metrics: Optional[list] = None
    ) -> Dict[str, float]:
        """
        评估模型

        Args:
            X: 输入特征
            y_true: 真实标签
            metrics: 要计算的指标列表 (None表示全部)

        Returns:
            评估指标字典
        """
        # 预测
        y_pred = self.predict(X)

        # 默认指标
        if metrics is None:
            metrics = ['mse', 'rmse', 'mae', 'mape', 'r2', 'max_error']

        results = {}

        # 计算各项指标
        if 'mse' in metrics:
            results['mse'] = mean_squared_error(y_true, y_pred)

        if 'rmse' in metrics:
            results['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))

        if 'mae' in metrics:
            results['mae'] = mean_absolute_error(y_true, y_pred)

        if 'mape' in metrics:
            # 平均绝对百分比误差
            mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
            results['mape'] = mape

        if 'r2' in metrics:
            results['r2'] = r2_score(y_true, y_pred)

        if 'max_error' in metrics:
            results['max_error'] = np.max(np.abs(y_true - y_pred))

        if 'median_error' in metrics:
            results['median_error'] = np.median(np.abs(y_true - y_pred))

        if 'std_error' in metrics:
            results['std_error'] = np.std(y_true - y_pred)

        return results

    def detailed_evaluation(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> Dict:
        """
        详细评估

        Args:
            X: 输入特征
            y_true: 真实标签

        Returns:
            详细评估结果
        """
        y_pred = self.predict(X)
        errors = y_true - y_pred
        abs_errors = np.abs(errors)
        rel_errors = abs_errors / (y_true + 1e-8) * 100

        results = {
            'predictions': {
                'mean': float(np.mean(y_pred)),
                'std': float(np.std(y_pred)),
                'min': float(np.min(y_pred)),
                'max': float(np.max(y_pred)),
                'median': float(np.median(y_pred))
            },
            'errors': {
                'mean': float(np.mean(errors)),
                'std': float(np.std(errors)),
                'min': float(np.min(errors)),
                'max': float(np.max(errors)),
                'median': float(np.median(errors))
            },
            'absolute_errors': {
                'mean': float(np.mean(abs_errors)),
                'std': float(np.std(abs_errors)),
                'min': float(np.min(abs_errors)),
                'max': float(np.max(abs_errors)),
                'median': float(np.median(abs_errors)),
                'percentile_90': float(np.percentile(abs_errors, 90)),
                'percentile_95': float(np.percentile(abs_errors, 95)),
                'percentile_99': float(np.percentile(abs_errors, 99))
            },
            'relative_errors': {
                'mean': float(np.mean(rel_errors)),
                'std': float(np.std(rel_errors)),
                'min': float(np.min(rel_errors)),
                'max': float(np.max(rel_errors)),
                'median': float(np.median(rel_errors))
            },
            'metrics': self.evaluate(X, y_true)
        }

        return results

    def compare_predictions(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        n_samples: int = 10
    ) -> pd.DataFrame:
        """
        比较预测和真实值

        Args:
            X: 输入特征
            y_true: 真实标签
            n_samples: 显示样本数

        Returns:
            比较结果DataFrame
        """
        y_pred = self.predict(X)

        # 随机选择样本
        indices = np.random.choice(len(X), min(n_samples, len(X)), replace=False)

        comparison = pd.DataFrame({
            '样本索引': indices,
            '真实效率': y_true[indices],
            '预测效率': y_pred[indices],
            '绝对误差': np.abs(y_true[indices] - y_pred[indices]),
            '相对误差(%)': np.abs(y_true[indices] - y_pred[indices]) / (y_true[indices] + 1e-8) * 100
        })

        return comparison

    def efficiency_distribution_analysis(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        bins: int = 10
    ) -> pd.DataFrame:
        """
        效率分布分析

        Args:
            X: 输入特征
            y_true: 真实标签
            bins: 分箱数量

        Returns:
            分布分析DataFrame
        """
        y_pred = self.predict(X)

        # 按效率范围分组
        efficiency_ranges = pd.cut(y_true, bins=bins)

        results = []
        for range_val in efficiency_ranges.categories:
            mask = efficiency_ranges == range_val

            if mask.sum() > 0:
                results.append({
                    '效率范围': str(range_val),
                    '样本数': mask.sum(),
                    '平均真实效率': y_true[mask].mean(),
                    '平均预测效率': y_pred[mask].mean(),
                    '平均绝对误差': np.abs(y_true[mask] - y_pred[mask]).mean(),
                    'R²分数': r2_score(y_true[mask], y_pred[mask]) if mask.sum() > 1 else np.nan
                })

        return pd.DataFrame(results)

    def feature_importance_analysis(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        feature_names: Optional[list] = None,
        perturbation_ratio: float = 0.1
    ) -> pd.DataFrame:
        """
        特征重要性分析 (基于扰动)

        Args:
            X: 输入特征
            y_true: 真实标签
            feature_names: 特征名称列表
            perturbation_ratio: 扰动比例

        Returns:
            特征重要性DataFrame
        """
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]

        # 基准预测
        baseline_pred = self.predict(X)
        baseline_mae = mean_absolute_error(y_true, baseline_pred)

        importances = []

        for i in range(X.shape[1]):
            # 扰动特征
            X_perturbed = X.copy()
            std = X[:, i].std()
            X_perturbed[:, i] += np.random.normal(0, std * perturbation_ratio, len(X))

            # 预测
            perturbed_pred = self.predict(X_perturbed)
            perturbed_mae = mean_absolute_error(y_true, perturbed_pred)

            # 计算重要性 (MAE增加量)
            importance = perturbed_mae - baseline_mae

            importances.append({
                '特征': feature_names[i],
                '重要性': importance,
                '基准MAE': baseline_mae,
                '扰动后MAE': perturbed_mae,
                'MAE增加百分比': (perturbed_mae - baseline_mae) / baseline_mae * 100
            })

        df = pd.DataFrame(importances)
        df = df.sort_values('重要性', ascending=False)

        return df

    def prediction_confidence(
        self,
        X: np.ndarray,
        n_samples: int = 100,
        dropout_rate: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测置信度估计 (使用Monte Carlo Dropout)

        Args:
            X: 输入特征
            n_samples: 采样次数
            dropout_rate: Dropout率

        Returns:
            预测均值和标准差
        """
        # 启用dropout进行多次预测
        self.model.train()

        predictions = []
        for _ in range(n_samples):
            pred = self.predict(X)
            predictions.append(pred)

        predictions = np.array(predictions)

        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        # 恢复eval模式
        self.model.eval()

        return mean_pred, std_pred

    def print_evaluation_report(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        dataset_name: str = "Test"
    ):
        """
        打印评估报告

        Args:
            X: 输入特征
            y_true: 真实标签
            dataset_name: 数据集名称
        """
        print(f"\n{'='*60}")
        print(f"{dataset_name} 数据集评估报告")
        print(f"{'='*60}")

        # 基本指标
        metrics = self.evaluate(X, y_true)
        print(f"\n基本指标:")
        print(f"  MSE:        {metrics['mse']:.4f}")
        print(f"  RMSE:       {metrics['rmse']:.4f}")
        print(f"  MAE:        {metrics['mae']:.4f}")
        print(f"  MAPE:       {metrics['mape']:.2f}%")
        print(f"  R² Score:   {metrics['r2']:.4f}")
        print(f"  Max Error:  {metrics['max_error']:.4f}")

        # 详细评估
        detailed = self.detailed_evaluation(X, y_true)

        print(f"\n预测统计:")
        print(f"  均值:  {detailed['predictions']['mean']:.4f}")
        print(f"  标准差: {detailed['predictions']['std']:.4f}")
        print(f"  范围:  [{detailed['predictions']['min']:.4f}, {detailed['predictions']['max']:.4f}]")

        print(f"\n误差统计:")
        print(f"  绝对误差均值:    {detailed['absolute_errors']['mean']:.4f}")
        print(f"  绝对误差中位数:  {detailed['absolute_errors']['median']:.4f}")
        print(f"  绝对误差90分位:  {detailed['absolute_errors']['percentile_90']:.4f}")
        print(f"  绝对误差95分位:  {detailed['absolute_errors']['percentile_95']:.4f}")

        print(f"\n相对误差:")
        print(f"  均值:  {detailed['relative_errors']['mean']:.2f}%")
        print(f"  中位数: {detailed['relative_errors']['median']:.2f}%")

        print(f"\n{'='*60}\n")


if __name__ == '__main__':
    # 测试评估器
    from src.models.mlp import EfficiencyPredictor
    from src.data.generator import MaterialDataGenerator
    from src.data.preprocessor import DataPreprocessor

    # 生成数据
    generator = MaterialDataGenerator()
    X, y = generator.generate(n_samples=1000)

    # 预处理
    preprocessor = DataPreprocessor()
    data = preprocessor.prepare_data(X, y)

    # 创建并训练模型 (简化版)
    model = EfficiencyPredictor(input_dim=10)

    # 创建评估器
    evaluator = ModelEvaluator(model)

    # 打印评估报告
    evaluator.print_evaluation_report(data['X_test'], data['y_test'])

    # 比较预测
    comparison = evaluator.compare_predictions(data['X_test'], data['y_test'], n_samples=5)
    print("\n预测对比:")
    print(comparison)
