#!/usr/bin/env python3
"""
生成太阳能电池材料数据
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from pathlib import Path
from src.data.generator import MaterialDataGenerator


def main():
    parser = argparse.ArgumentParser(description='生成太阳能电池材料数据')
    parser.add_argument('--n_samples', type=int, default=10000,
                       help='样本数量 (默认: 10000)')
    parser.add_argument('--output', type=str, default='data/sample/materials.csv',
                       help='输出文件路径')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')

    args = parser.parse_args()

    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 生成数据
    print(f"开始生成 {args.n_samples} 个样本...")
    generator = MaterialDataGenerator()
    generator.save_data(args.output, n_samples=args.n_samples, random_seed=args.seed)

    print(f"\n数据生成完成! 保存到: {args.output}")


if __name__ == '__main__':
    main()
