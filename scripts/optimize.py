#!/usr/bin/env python3
"""
优化材料参数以获得最佳效率
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import json

from src.models.mlp import EfficiencyPredictor, AdvancedMLP
from src.models.cnn import CNN1DPredictor
from src.models.attention import AttentionPredictor
from src.optimization.gradient_optimizer import GradientOptimizer, AdamOptimizer
from src.optimization.bayesian_optimizer import SimpleBayesianOptimizer
from src.optimization.genetic_optimizer import GeneticOptimizer, AdaptiveGeneticOptimizer
from src.visualization.plotter import OptimizationPlotter


def load_config(config_path='config.yaml'):
    """加载配置"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"警告: 配置文件未找到，使用默认配置")
        return {}


def load_model(model_path, model_type='mlp', input_dim=10):
    """加载模型"""
    if model_type == 'mlp':
        model = EfficiencyPredictor(input_dim=input_dim)
    elif model_type == 'advanced_mlp':
        model = AdvancedMLP(input_dim=input_dim)
    elif model_type == 'cnn':
        model = CNN1DPredictor(input_dim=input_dim)
    elif model_type == 'attention':
        model = AttentionPredictor(input_dim=input_dim)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


def get_param_bounds(config):
    """获取参数边界"""
    params = config.get('data', {}).get('parameters', {})

    # 默认参数
    default_bounds = {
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

    if params:
        bounds = {name: (p['min'], p['max']) for name, p in params.items()}
    else:
        bounds = default_bounds

    return bounds


def main():
    parser = argparse.ArgumentParser(description='优化太阳能电池材料参数')
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('--model_type', type=str, default='mlp',
                       choices=['mlp', 'advanced_mlp', 'cnn', 'attention'],
                       help='模型类型')
    parser.add_argument('--method', type=str, default='bayesian',
                       choices=['gradient', 'adam', 'bayesian', 'genetic', 'adaptive_genetic'],
                       help='优化方法')
    parser.add_argument('--n_trials', type=int, default=100,
                       help='优化迭代次数')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='结果保存目录')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径')
    parser.add_argument('--no_plot', action='store_true',
                       help='不显示图表')

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    print("="*60)
    print("太阳能电池材料参数优化")
    print("="*60)

    # 加载模型
    print(f"\n1. 加载模型: {args.model_path}")
    model = load_model(args.model_path, args.model_type)
    print("   模型加载成功!")

    # 获取参数边界
    param_bounds = get_param_bounds(config)
    print(f"\n2. 参数边界:")
    for name, (min_val, max_val) in param_bounds.items():
        print(f"   {name}: [{min_val}, {max_val}]")

    # 创建优化器
    print(f"\n3. 创建优化器: {args.method}")

    if args.method == 'gradient':
        optimizer = GradientOptimizer(model, param_bounds)
        result = optimizer.optimize(
            n_iterations=args.n_trials,
            learning_rate=0.01,
            verbose=True
        )
    elif args.method == 'adam':
        optimizer = AdamOptimizer(model, param_bounds)
        result = optimizer.optimize(
            n_iterations=args.n_trials,
            learning_rate=0.01,
            verbose=True
        )
    elif args.method == 'bayesian':
        optimizer = SimpleBayesianOptimizer(model, param_bounds)
        result = optimizer.optimize(
            n_trials=args.n_trials,
            verbose=True
        )
    elif args.method == 'genetic':
        optimizer = GeneticOptimizer(model, param_bounds)
        result = optimizer.optimize(
            population_size=50,
            n_generations=args.n_trials,
            verbose=True
        )
    elif args.method == 'adaptive_genetic':
        optimizer = AdaptiveGeneticOptimizer(model, param_bounds)
        result = optimizer.optimize(
            population_size=50,
            n_generations=args.n_trials,
            verbose=True
        )

    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存最佳参数
    results_dict = {
        'method': args.method,
        'best_efficiency': float(result.best_efficiency),
        'best_params': {
            name: float(value)
            for name, value in zip(param_bounds.keys(), result.best_params)
        },
        'n_trials': args.n_trials
    }

    result_path = output_dir / f"optimization_{args.method}.json"
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到: {result_path}")

    # 可视化
    if not args.no_plot:
        print("\n4. 生成可视化...")
        plotter = OptimizationPlotter()

        # 优化进度
        if hasattr(result, 'history'):
            efficiencies = result.history.get('efficiency', [])
        elif hasattr(result, 'all_efficiencies'):
            efficiencies = result.all_efficiencies
        elif hasattr(result, 'fitness_history'):
            efficiencies = result.fitness_history
        else:
            efficiencies = []

        if efficiencies:
            plotter.plot_optimization_progress(
                efficiencies,
                title=f"{args.method.title()} Optimization Progress",
                save_path=output_dir / f"optimization_{args.method}_progress.png"
            )

        # 参数演化
        if hasattr(result, 'history') and 'params' in result.history:
            plotter.plot_parameter_evolution(
                result.history['params'],
                list(param_bounds.keys()),
                save_path=output_dir / f"optimization_{args.method}_params.png"
            )

    print("\n优化完成!")
    print(f"最佳效率: {result.best_efficiency:.4f}%")


if __name__ == '__main__':
    main()
