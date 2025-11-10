"""
材料数据生成器
生成太阳能电池材料特性数据和对应的光电转换效率
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
import yaml


class MaterialDataGenerator:
    """太阳能电池材料数据生成器"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化数据生成器

        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.param_ranges = self.config['data']['parameters']
        self.feature_names = list(self.param_ranges.keys())

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置文件"""
        if config_path is None:
            config_path = 'config.yaml'

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            # 使用默认配置
            return self._default_config()

    def _default_config(self) -> Dict:
        """默认配置"""
        return {
            'data': {
                'parameters': {
                    'band_gap': {'min': 1.0, 'max': 4.0},
                    'carrier_mobility': {'min': 0.1, 'max': 1000.0},
                    'absorption_coefficient': {'min': 1000.0, 'max': 1000000.0},
                    'thickness': {'min': 0.1, 'max': 10.0},
                    'doping_concentration': {'min': 1e14, 'max': 1e20},
                    'electron_affinity': {'min': 3.0, 'max': 5.0},
                    'dielectric_constant': {'min': 5.0, 'max': 20.0},
                    'recombination_lifetime': {'min': 1.0, 'max': 1000.0},
                    'surface_passivation': {'min': 0.0, 'max': 1.0},
                    'optical_loss': {'min': 0.0, 'max': 30.0}
                }
            }
        }

    def generate(self, n_samples: int = 1000, random_seed: Optional[int] = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成材料数据

        Args:
            n_samples: 样本数量
            random_seed: 随机种子

        Returns:
            X: 材料特性矩阵 (n_samples, n_features)
            y: 光电转换效率 (n_samples,)
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        X = self._generate_features(n_samples)
        y = self._calculate_efficiency(X)

        return X, y

    def _generate_features(self, n_samples: int) -> np.ndarray:
        """生成材料特性"""
        features = []

        for param_name in self.feature_names:
            param_range = self.param_ranges[param_name]
            min_val = param_range['min']
            max_val = param_range['max']

            # 对某些参数使用对数尺度
            if param_name in ['carrier_mobility', 'absorption_coefficient', 'doping_concentration']:
                values = np.random.uniform(np.log10(min_val), np.log10(max_val), n_samples)
                values = 10 ** values
            else:
                values = np.random.uniform(min_val, max_val, n_samples)

            features.append(values)

        return np.column_stack(features)

    def _calculate_efficiency(self, X: np.ndarray) -> np.ndarray:
        """
        基于材料特性计算光电转换效率
        使用物理启发的公式和非线性关系

        Args:
            X: 材料特性矩阵

        Returns:
            效率值 (0-30%)
        """
        # 提取各个参数
        band_gap = X[:, 0]
        carrier_mobility = X[:, 1]
        absorption_coef = X[:, 2]
        thickness = X[:, 3]
        doping_conc = X[:, 4]
        electron_affinity = X[:, 5]
        dielectric_const = X[:, 6]
        recomb_lifetime = X[:, 7]
        surface_pass = X[:, 8]
        optical_loss = X[:, 9]

        # 理想带隙 (约1.34 eV - Shockley-Queisser极限)
        band_gap_factor = 1.0 - 0.3 * np.abs(band_gap - 1.34) ** 1.5

        # 载流子传输效率
        mobility_factor = np.tanh(np.log10(carrier_mobility) / 3.0)

        # 光吸收效率
        absorption_factor = 1.0 - np.exp(-absorption_coef * thickness * 1e-4 / 1e5)

        # 掺杂优化 (适中的掺杂浓度最佳)
        optimal_doping = 1e17
        doping_factor = np.exp(-((np.log10(doping_conc) - np.log10(optimal_doping)) ** 2) / 4.0)

        # 电子亲和能影响 (约4.0 eV最优)
        affinity_factor = 1.0 - 0.2 * np.abs(electron_affinity - 4.0)

        # 介电常数影响 (约12最优)
        dielectric_factor = 1.0 - 0.05 * np.abs(dielectric_const - 12.0) / 7.0

        # 复合寿命影响
        lifetime_factor = np.tanh(np.log10(recomb_lifetime) / 2.5)

        # 表面钝化质量 (直接比例)
        passivation_factor = surface_pass

        # 光学损失 (直接扣除)
        loss_factor = 1.0 - optical_loss / 100.0

        # 综合效率计算
        base_efficiency = 30.0  # 理论最大效率

        efficiency = base_efficiency * (
            band_gap_factor * 0.25 +
            mobility_factor * 0.15 +
            absorption_factor * 0.15 +
            doping_factor * 0.10 +
            affinity_factor * 0.10 +
            dielectric_factor * 0.05 +
            lifetime_factor * 0.10 +
            passivation_factor * 0.10
        ) * loss_factor

        # 添加一些随机噪声模拟测量误差
        noise = np.random.normal(0, 0.5, len(efficiency))
        efficiency += noise

        # 确保效率在合理范围内
        efficiency = np.clip(efficiency, 0, 30)

        return efficiency

    def generate_dataframe(self, n_samples: int = 1000, random_seed: Optional[int] = 42) -> pd.DataFrame:
        """
        生成DataFrame格式的数据

        Args:
            n_samples: 样本数量
            random_seed: 随机种子

        Returns:
            包含材料特性和效率的DataFrame
        """
        X, y = self.generate(n_samples, random_seed)

        df = pd.DataFrame(X, columns=self.feature_names)
        df['efficiency'] = y

        return df

    def save_data(self, filepath: str, n_samples: int = 1000, random_seed: Optional[int] = 42):
        """
        生成并保存数据到文件

        Args:
            filepath: 保存路径
            n_samples: 样本数量
            random_seed: 随机种子
        """
        df = self.generate_dataframe(n_samples, random_seed)
        df.to_csv(filepath, index=False)
        print(f"数据已保存到: {filepath}")
        print(f"样本数量: {len(df)}")
        print(f"平均效率: {df['efficiency'].mean():.2f}%")
        print(f"最大效率: {df['efficiency'].max():.2f}%")


if __name__ == '__main__':
    # 测试数据生成器
    generator = MaterialDataGenerator()
    X, y = generator.generate(n_samples=100)

    print("生成的数据形状:", X.shape, y.shape)
    print("效率统计:")
    print(f"  平均值: {y.mean():.2f}%")
    print(f"  标准差: {y.std():.2f}%")
    print(f"  最小值: {y.min():.2f}%")
    print(f"  最大值: {y.max():.2f}%")
