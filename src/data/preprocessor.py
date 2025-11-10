"""
数据预处理器
对材料数据进行标准化、归一化和划分
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, scaling_method: str = 'standard'):
        """
        初始化预处理器

        Args:
            scaling_method: 缩放方法 ('standard' 或 'minmax')
        """
        self.scaling_method = scaling_method
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_names = None

        if scaling_method == 'standard':
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        elif scaling_method == 'minmax':
            self.feature_scaler = MinMaxScaler()
            self.target_scaler = MinMaxScaler()
        else:
            raise ValueError(f"不支持的缩放方法: {scaling_method}")

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        拟合并转换数据

        Args:
            X: 特征矩阵
            y: 目标向量

        Returns:
            X_scaled: 缩放后的特征矩阵
            y_scaled: 缩放后的目标向量
        """
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y.reshape(-1, 1)).ravel()

        return X_scaled, y_scaled

    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        转换数据 (使用已拟合的缩放器)

        Args:
            X: 特征矩阵
            y: 目标向量 (可选)

        Returns:
            X_scaled: 缩放后的特征矩阵
            y_scaled: 缩放后的目标向量 (如果提供)
        """
        if self.feature_scaler is None:
            raise ValueError("缩放器未拟合，请先调用 fit_transform")

        X_scaled = self.feature_scaler.transform(X)

        if y is not None:
            y_scaled = self.target_scaler.transform(y.reshape(-1, 1)).ravel()
            return X_scaled, y_scaled

        return X_scaled, None

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        逆转换目标值

        Args:
            y_scaled: 缩放后的目标值

        Returns:
            y: 原始尺度的目标值
        """
        if self.target_scaler is None:
            raise ValueError("目标缩放器未拟合")

        return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()

    def inverse_transform_features(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        逆转换特征值

        Args:
            X_scaled: 缩放后的特征矩阵

        Returns:
            X: 原始尺度的特征矩阵
        """
        if self.feature_scaler is None:
            raise ValueError("特征缩放器未拟合")

        return self.feature_scaler.inverse_transform(X_scaled)

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: Optional[int] = 42
    ) -> Dict[str, np.ndarray]:
        """
        划分数据集

        Args:
            X: 特征矩阵
            y: 目标向量
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_seed: 随机种子

        Returns:
            包含训练、验证和测试集的字典
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "比例之和必须为1"

        # 首先分离出测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_ratio,
            random_state=random_seed
        )

        # 从剩余数据中分离出验证集
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio_adjusted,
            random_state=random_seed
        )

        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test
        }

    def prepare_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: Optional[int] = 42,
        scale: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        完整的数据准备流程：划分和缩放

        Args:
            X: 特征矩阵
            y: 目标向量
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_seed: 随机种子
            scale: 是否进行缩放

        Returns:
            包含所有数据集的字典
        """
        # 划分数据
        data = self.split_data(X, y, train_ratio, val_ratio, test_ratio, random_seed)

        if scale:
            # 在训练集上拟合缩放器
            data['X_train'], data['y_train'] = self.fit_transform(
                data['X_train'], data['y_train']
            )

            # 转换验证集和测试集
            data['X_val'], data['y_val'] = self.transform(
                data['X_val'], data['y_val']
            )
            data['X_test'], data['y_test'] = self.transform(
                data['X_test'], data['y_test']
            )

        return data

    def save_scalers(self, filepath: str):
        """
        保存缩放器

        Args:
            filepath: 保存路径 (不含扩展名)
        """
        joblib.dump(self.feature_scaler, f"{filepath}_feature_scaler.pkl")
        joblib.dump(self.target_scaler, f"{filepath}_target_scaler.pkl")
        print(f"缩放器已保存到: {filepath}_*.pkl")

    def load_scalers(self, filepath: str):
        """
        加载缩放器

        Args:
            filepath: 加载路径 (不含扩展名)
        """
        self.feature_scaler = joblib.load(f"{filepath}_feature_scaler.pkl")
        self.target_scaler = joblib.load(f"{filepath}_target_scaler.pkl")
        print(f"缩放器已从 {filepath}_*.pkl 加载")

    def get_statistics(self, data: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        获取数据集统计信息

        Args:
            data: 数据字典

        Returns:
            统计信息DataFrame
        """
        stats = []

        for split in ['train', 'val', 'test']:
            X_key = f'X_{split}'
            y_key = f'y_{split}'

            if X_key in data and y_key in data:
                stats.append({
                    '数据集': split,
                    '样本数': len(data[X_key]),
                    '特征数': data[X_key].shape[1] if len(data[X_key].shape) > 1 else 1,
                    '效率均值': data[y_key].mean(),
                    '效率标准差': data[y_key].std(),
                    '效率最小值': data[y_key].min(),
                    '效率最大值': data[y_key].max()
                })

        return pd.DataFrame(stats)


if __name__ == '__main__':
    # 测试预处理器
    from generator import MaterialDataGenerator

    # 生成测试数据
    generator = MaterialDataGenerator()
    X, y = generator.generate(n_samples=1000)

    # 预处理
    preprocessor = DataPreprocessor(scaling_method='standard')
    data = preprocessor.prepare_data(X, y)

    # 显示统计信息
    print("\n数据集统计信息:")
    print(preprocessor.get_statistics(data))
