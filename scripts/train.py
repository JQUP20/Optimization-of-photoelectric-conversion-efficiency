#!/usr/bin/env python3
"""
训练效率预测模型
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
import numpy as np
from pathlib import Path
import torch

from src.data.generator import MaterialDataGenerator
from src.data.preprocessor import DataPreprocessor
from src.models.mlp import EfficiencyPredictor, AdvancedMLP
from src.models.cnn import CNN1DPredictor
from src.models.attention import AttentionPredictor
from src.training.trainer import ModelTrainer
from src.training.evaluator import ModelEvaluator
from src.visualization.plotter import TrainingPlotter


def load_config(config_path='config.yaml'):
    """加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"警告: 配置文件 {config_path} 未找到，使用默认配置")
        return {}


def create_model(model_type, input_dim, config):
    """创建模型"""
    if model_type == 'mlp':
        return EfficiencyPredictor(
            input_dim=input_dim,
            hidden_dims=config.get('model', {}).get('hidden_dims', [128, 64, 32]),
            dropout=config.get('model', {}).get('dropout', 0.2)
        )
    elif model_type == 'advanced_mlp':
        return AdvancedMLP(
            input_dim=input_dim,
            hidden_dims=config.get('model', {}).get('hidden_dims', [256, 128, 64, 32]),
            dropout=config.get('model', {}).get('dropout', 0.3)
        )
    elif model_type == 'cnn':
        return CNN1DPredictor(input_dim=input_dim)
    elif model_type == 'attention':
        return AttentionPredictor(input_dim=input_dim)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def main():
    parser = argparse.ArgumentParser(description='训练效率预测模型')
    parser.add_argument('--model', type=str, default='mlp',
                       choices=['mlp', 'advanced_mlp', 'cnn', 'attention'],
                       help='模型类型')
    parser.add_argument('--n_samples', type=int, default=10000,
                       help='训练样本数量')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--output_dir', type=str, default='models/saved',
                       help='模型保存目录')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径')
    parser.add_argument('--no_plot', action='store_true',
                       help='不显示图表')

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    print("="*60)
    print("太阳能电池效率预测模型训练")
    print("="*60)

    # 生成数据
    print(f"\n1. 生成训练数据 ({args.n_samples} 个样本)...")
    generator = MaterialDataGenerator()
    X, y = generator.generate(n_samples=args.n_samples)
    print(f"   数据形状: X={X.shape}, y={y.shape}")
    print(f"   效率范围: [{y.min():.2f}%, {y.max():.2f}%]")

    # 数据预处理
    print("\n2. 数据预处理...")
    preprocessor = DataPreprocessor(scaling_method='standard')
    data = preprocessor.prepare_data(X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)

    print("\n   数据集统计:")
    stats = preprocessor.get_statistics(data)
    print(stats.to_string(index=False))

    # 创建模型
    print(f"\n3. 创建模型 ({args.model})...")
    model = create_model(args.model, input_dim=X.shape[1], config=config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   模型参数数量: {n_params:,}")

    # 训练
    print(f"\n4. 开始训练 ({args.epochs} 轮)...")
    trainer = ModelTrainer(model, learning_rate=args.lr)
    trainer.setup_scheduler('reduce_on_plateau', factor=0.5, patience=10)

    history = trainer.fit(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=args.epochs,
        batch_size=args.batch_size,
        early_stopping=True,
        patience=15,
        verbose=True
    )

    # 评估
    print("\n5. 评估模型...")
    evaluator = ModelEvaluator(model)

    # 在测试集上评估
    evaluator.print_evaluation_report(data['X_test'], data['y_test'], "Test")

    # 保存模型
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{args.model}_best.pth"
    trainer.save_model(str(model_path))

    # 保存缩放器
    scaler_path = output_dir / "scaler"
    preprocessor.save_scalers(str(scaler_path))

    # 可视化
    if not args.no_plot:
        print("\n6. 生成可视化...")
        plotter = TrainingPlotter()

        # 训练历史
        plotter.plot_training_history(
            history,
            save_path=output_dir / "training_history.png"
        )

        # 预测对比
        y_pred = trainer.predict(data['X_test'])
        y_test_original = preprocessor.inverse_transform_target(data['y_test'])
        y_pred_original = preprocessor.inverse_transform_target(y_pred)

        plotter.plot_predictions(
            y_test_original,
            y_pred_original,
            save_path=output_dir / "predictions.png"
        )

    print("\n训练完成!")
    print(f"模型已保存到: {model_path}")


if __name__ == '__main__':
    main()
