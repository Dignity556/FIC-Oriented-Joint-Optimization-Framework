# utils/logger.py
import logging
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional


class Logger:
    """训练日志记录器"""
    def __init__(self, log_dir: str, exp_name: Optional[str] = None):
        if exp_name is None:
            exp_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(log_dir, exp_name)
        os.makedirs(self.log_dir, exist_ok=True)

        # 文件日志
        self.logger = logging.getLogger(exp_name)
        self.logger.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(self.log_dir, "train.log"))
        fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        self.logger.addHandler(fh)

        # 控制台日志
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        self.logger.addHandler(ch)

        # 指标历史
        self.metrics = {}

    def log(self, message: str):
        self.logger.info(message)

    def log_metrics(self, metrics: Dict[str, float], step: int):
        """记录标量指标"""
        for k, v in metrics.items():
            if k not in self.metrics:
                self.metrics[k] = {'steps': [], 'values': []}
            self.metrics[k]['steps'].append(step)
            self.metrics[k]['values'].append(v)
        self.logger.info(f"Step {step}: {metrics}")

    def save_metrics(self):
        """保存指标到 JSON"""
        with open(os.path.join(self.log_dir, "metrics.json"), 'w') as f:
            json.dump(self.metrics, f, indent=2)

    def plot_curves(self):
        """绘制训练曲线"""
        for name, data in self.metrics.items():
            plt.figure()
            plt.plot(data['steps'], data['values'], label=name)
            plt.xlabel('Step')
            plt.ylabel(name)
            plt.title(f'{name} over training')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(self.log_dir, f'{name}.png'))
            plt.close()

    def save_model(self, model, name: str, step: int):
        """保存模型检查点"""
        import torch
        path = os.path.join(self.log_dir, f"{name}_step{step}.pth")
        torch.save(model.state_dict(), path)
        return path


class Visualizer:
    """可视化工具"""
    @staticmethod
    def plot_fic_scores(scores_before: Dict[str, float], scores_after: Dict[str, float],
                        title: str = "FIC Scores Before vs After", save_path: Optional[str] = None):
        """绘制 FIC 分数对比柱状图"""
        labels = list(scores_before.keys())
        before = [scores_before[k] for k in labels]
        after = [scores_after[k] for k in labels]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots()
        ax.bar(x - width/2, before, width, label='Before')
        ax.bar(x + width/2, after, width, label='After')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(True, axis='y')

        if save_path:
            plt.savefig(save_path)
        plt.show()

    @staticmethod
    def plot_uncertainty(utilities: List[float], uncertainties: List[float],
                         title: str = "Utility vs Uncertainty", save_path: Optional[str] = None):
        """绘制效用与不确定性的散点图"""
        plt.figure()
        plt.scatter(utilities, uncertainties, alpha=0.6)
        plt.xlabel('Utility')
        plt.ylabel('Total Uncertainty')
        plt.title(title)
        plt.grid(True)
        if save_path:
            plt.savefig(save_path)
        plt.show()