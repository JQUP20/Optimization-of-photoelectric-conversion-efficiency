"""
模型训练器
提供完整的训练流程和工具
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from typing import Dict, Optional, Tuple, List
import time
from pathlib import Path
import json


class ModelTrainer:
    """深度学习模型训练器"""

    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        learning_rate: float = 0.001,
        optimizer_name: str = 'adam',
        loss_function: str = 'mse'
    ):
        """
        初始化训练器

        Args:
            model: 要训练的模型
            device: 设备 ('cuda' 或 'cpu', None自动选择)
            learning_rate: 学习率
            optimizer_name: 优化器名称
            loss_function: 损失函数名称
        """
        # 设备选择
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.learning_rate = learning_rate

        # 优化器
        self.optimizer = self._create_optimizer(optimizer_name)

        # 损失函数
        self.criterion = self._create_loss_function(loss_function)

        # 学习率调度器
        self.scheduler = None

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_mae': [],
            'val_mae': [],
            'learning_rates': []
        }

        # 早停
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0

    def _create_optimizer(self, optimizer_name: str) -> optim.Optimizer:
        """创建优化器"""
        optimizers = {
            'adam': optim.Adam(self.model.parameters(), lr=self.learning_rate),
            'adamw': optim.AdamW(self.model.parameters(), lr=self.learning_rate),
            'sgd': optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9),
            'rmsprop': optim.RMSprop(self.model.parameters(), lr=self.learning_rate)
        }

        if optimizer_name.lower() not in optimizers:
            raise ValueError(f"不支持的优化器: {optimizer_name}")

        return optimizers[optimizer_name.lower()]

    def _create_loss_function(self, loss_name: str) -> nn.Module:
        """创建损失函数"""
        losses = {
            'mse': nn.MSELoss(),
            'mae': nn.L1Loss(),
            'huber': nn.HuberLoss(),
            'smooth_l1': nn.SmoothL1Loss()
        }

        if loss_name.lower() not in losses:
            raise ValueError(f"不支持的损失函数: {loss_name}")

        return losses[loss_name.lower()]

    def setup_scheduler(self, scheduler_type: str = 'reduce_on_plateau', **kwargs):
        """
        设置学习率调度器

        Args:
            scheduler_type: 调度器类型
            **kwargs: 调度器参数
        """
        if scheduler_type == 'reduce_on_plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 10),
                verbose=True
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=kwargs.get('step_size', 30),
                gamma=kwargs.get('gamma', 0.1)
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=kwargs.get('T_max', 50)
            )

    def train_epoch(
        self,
        train_loader: DataLoader
    ) -> Tuple[float, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器

        Returns:
            平均损失和平均MAE
        """
        self.model.train()
        total_loss = 0
        total_mae = 0
        n_batches = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(batch_x).squeeze()

            # 计算损失
            loss = self.criterion(outputs, batch_y)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            total_mae += torch.mean(torch.abs(outputs - batch_y)).item()
            n_batches += 1

        avg_loss = total_loss / n_batches
        avg_mae = total_mae / n_batches

        return avg_loss, avg_mae

    def validate(
        self,
        val_loader: DataLoader
    ) -> Tuple[float, float]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器

        Returns:
            平均损失和平均MAE
        """
        self.model.eval()
        total_loss = 0
        total_mae = 0
        n_batches = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                # 前向传播
                outputs = self.model(batch_x).squeeze()

                # 计算损失
                loss = self.criterion(outputs, batch_y)

                # 统计
                total_loss += loss.item()
                total_mae += torch.mean(torch.abs(outputs - batch_y)).item()
                n_batches += 1

        avg_loss = total_loss / n_batches
        avg_mae = total_mae / n_batches

        return avg_loss, avg_mae

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        early_stopping: bool = True,
        patience: int = 15,
        min_delta: float = 0.0001,
        verbose: bool = True,
        checkpoint_path: Optional[str] = None
    ) -> Dict:
        """
        训练模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征 (可选)
            y_val: 验证标签 (可选)
            epochs: 训练轮数
            batch_size: 批次大小
            early_stopping: 是否使用早停
            patience: 早停耐心值
            min_delta: 早停最小改善
            verbose: 是否打印训练信息
            checkpoint_path: 检查点保存路径

        Returns:
            训练历史
        """
        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )

        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val)
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False
            )

        # 训练循环
        start_time = time.time()

        for epoch in range(epochs):
            # 训练
            train_loss, train_mae = self.train_epoch(train_loader)

            # 验证
            if val_loader is not None:
                val_loss, val_mae = self.validate(val_loader)
            else:
                val_loss, val_mae = train_loss, train_mae

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_mae'].append(train_mae)
            self.history['val_mae'].append(val_mae)
            self.history['learning_rates'].append(
                self.optimizer.param_groups[0]['lr']
            )

            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 早停检查
            if early_stopping:
                if val_loss < self.best_val_loss - min_delta:
                    self.best_val_loss = val_loss
                    self.best_model_state = self.model.state_dict().copy()
                    self.patience_counter = 0

                    # 保存检查点
                    if checkpoint_path:
                        self.save_checkpoint(checkpoint_path, epoch, val_loss)
                else:
                    self.patience_counter += 1

                if self.patience_counter >= patience:
                    if verbose:
                        print(f"\n早停触发 at epoch {epoch + 1}")
                    break

            # 打印进度
            if verbose and (epoch + 1) % 10 == 0:
                elapsed = time.time() - start_time
                print(f"Epoch [{epoch + 1}/{epochs}] "
                      f"Train Loss: {train_loss:.4f} MAE: {train_mae:.4f} | "
                      f"Val Loss: {val_loss:.4f} MAE: {val_mae:.4f} | "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.6f} | "
                      f"Time: {elapsed:.1f}s")

        # 恢复最佳模型
        if early_stopping and self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            if verbose:
                print(f"\n已恢复最佳模型 (val_loss: {self.best_val_loss:.4f})")

        total_time = time.time() - start_time
        if verbose:
            print(f"\n训练完成! 总时间: {total_time:.1f}s")

        return self.history

    def save_checkpoint(self, path: str, epoch: int, val_loss: float):
        """保存训练检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'history': self.history
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """加载训练检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        print(f"已加载检查点 (epoch {checkpoint['epoch']}, val_loss: {checkpoint['val_loss']:.4f})")

    def save_model(self, path: str):
        """保存模型"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"模型已保存到: {path}")

    def load_model(self, path: str):
        """加载模型"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"模型已从 {path} 加载")

    def predict(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """
        批量预测

        Args:
            X: 输入特征
            batch_size: 批次大小

        Returns:
            预测结果
        """
        self.model.eval()
        predictions = []

        dataset = TensorDataset(torch.FloatTensor(X))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x).squeeze()
                predictions.append(outputs.cpu().numpy())

        return np.concatenate(predictions)


if __name__ == '__main__':
    # 测试训练器
    from src.models.mlp import EfficiencyPredictor
    from src.data.generator import MaterialDataGenerator

    # 生成数据
    generator = MaterialDataGenerator()
    X, y = generator.generate(n_samples=1000)

    # 划分数据
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # 创建模型
    model = EfficiencyPredictor(input_dim=10)

    # 创建训练器
    trainer = ModelTrainer(model, learning_rate=0.001)
    trainer.setup_scheduler('reduce_on_plateau')

    # 训练
    history = trainer.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=32,
        verbose=True
    )

    print("\n训练完成!")
