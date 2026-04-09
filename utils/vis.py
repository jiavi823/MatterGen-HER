import warnings
warnings.filterwarnings('ignore')

# 尝试导入matplotlib
matplotlib_available = True
try:
    # 设置非交互式后端
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import pandas as pd
    from typing import List, Dict, Optional, Tuple
    from pathlib import Path
    import json
    from pymatgen.core import Structure
    from mpl_toolkits.mplot3d import Axes3D
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 设置样式
    sns.set_style("whitegrid")
    sns.set_palette("husl")
except Exception as e:
    print(f"Matplotlib导入失败: {e}")
    matplotlib_available = False


class LossVisualizer:
    """损失曲线可视化器"""
    
    def __init__(self, output_dir: str = "results"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.loss_history = {
            'total': [],
            'noise': [],
            'her': [],
            'stability': [],
            'synthesis': []
        }
    
    def update_loss(self, loss_dict: Dict[str, float]):
        """
        更新损失历史
        
        Args:
            loss_dict: 损失字典
        """
        for key in self.loss_history:
            if key in loss_dict:
                self.loss_history[key].append(loss_dict[key])
    
    def plot_loss_curve(self, save_path: Optional[str] = None):
        """
        绘制损失曲线
        
        Args:
            save_path: 保存路径
        """
        if not matplotlib_available:
            print("Matplotlib不可用，跳过可视化")
            return
            
        if save_path is None:
            save_path = self.output_dir / "loss_curve.png"
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('训练损失曲线', fontsize=16, fontweight='bold')
        
        # 总损失
        axes[0, 0].plot(self.loss_history['total'], label='总损失', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('总损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 噪声损失
        axes[0, 1].plot(self.loss_history['noise'], label='噪声损失', linewidth=2, color='orange')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('噪声预测损失')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # HER损失
        axes[1, 0].plot(self.loss_history['her'], label='HER损失', linewidth=2, color='green')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('HER活性损失')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 稳定性和合成性损失
        axes[1, 1].plot(self.loss_history['stability'], label='稳定性损失', linewidth=2, color='blue')
        axes[1, 1].plot(self.loss_history['synthesis'], label='合成性损失', linewidth=2, color='red')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('稳定性和合成性损失')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"损失曲线已保存到: {save_path}")


class HERPerformanceVisualizer:
    """HER性能可视化器"""
    
    def __init__(self, output_dir: str = "results"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_her_distribution(self, 
                              delta_g_h_values: List[float],
                              her_scores: Optional[List[float]] = None,
                              save_path: Optional[str] = None):
        """
        绘制ΔG_H分布图
        
        Args:
            delta_g_h_values: ΔG_H值列表
            her_scores: HER评分列表（可选）
            save_path: 保存路径
        """
        if not matplotlib_available:
            print("Matplotlib不可用，跳过可视化")
            return
            
        if save_path is None:
            save_path = self.output_dir / "her_performance.png"
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle('HER催化活性分析', fontsize=16, fontweight='bold')
        
        # ΔG_H分布直方图
        axes[0].hist(delta_g_h_values, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        axes[0].axvline(x=0.0, color='red', linestyle='--', linewidth=2, label='最优值 (0 eV)')
        axes[0].axvline(x=0.1, color='orange', linestyle='--', linewidth=1, label='容差范围 (±0.1 eV)')
        axes[0].axvline(x=-0.1, color='orange', linestyle='--', linewidth=1)
        axes[0].set_xlabel('ΔG_H (eV)')
        axes[0].set_ylabel('频数')
        axes[0].set_title('ΔG_H分布')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # HER评分分布
        if her_scores is None:
            her_scores = [np.exp(-(dg**2) / (2 * 0.1**2)) for dg in delta_g_h_values]
        axes[1].hist(her_scores, bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
        axes[1].axvline(x=0.8, color='red', linestyle='--', linewidth=2, label='高活性阈值 (0.8)')
        axes[1].set_xlabel('HER评分')
        axes[1].set_ylabel('频数')
        axes[1].set_title('HER活性评分分布')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"HER性能图已保存到: {save_path_str}")
    
    def plot_volcano_plot(self,
                         delta_g_h_values: List[float],
                         overpotentials: List[float],
                         save_path: Optional[str] = None):
        """
        绘制火山图
        
        Args:
            delta_g_h_values: ΔG_H值列表
            overpotentials: 过电位列表
            save_path: 保存路径
        """
        if not matplotlib_available:
            print("Matplotlib不可用，跳过可视化")
            return
            
        if save_path is None:
            save_path = self.output_dir / "volcano_plot.png"
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 火山图曲线
        dg_range = np.linspace(-0.5, 0.5, 100)
        activity = np.exp(-(dg_range**2) / (2 * 0.1**2))
        
        ax.plot(dg_range, activity, 'b-', linewidth=2, label='理论火山曲线')
        
        # 实际数据点
        ax.scatter(delta_g_h_values, overpotentials, 
                 c='red', s=50, alpha=0.6, label='生成材料')
        
        # 标记最优区域
        ax.axvspan(-0.1, 0.1, alpha=0.2, color='green', label='最优区域')
        ax.axvline(x=0.0, color='green', linestyle='--', linewidth=2)
        
        ax.set_xlabel('ΔG_H (eV)', fontsize=12)
        ax.set_ylabel('过电位 (V)', fontsize=12)
        ax.set_title('HER火山图', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"火山图已保存到: {save_path_str}")


class StabilityVisualizer:
    """稳定性可视化器"""
    
    def __init__(self, output_dir: str = "results"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_stability_curve(self,
                             formation_energies: List[float],
                             hull_energies: List[float],
                             stability_scores: List[float],
                             save_path: Optional[str] = None):
        """
        绘制稳定性曲线
        
        Args:
            formation_energies: 形成能列表
            hull_energies: Hull能量列表
            stability_scores: 稳定性评分列表
            save_path: 保存路径
        """
        if not matplotlib_available:
            print("Matplotlib不可用，跳过可视化")
            return
            
        if save_path is None:
            save_path = self.output_dir / "stability_curve.png"
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('材料稳定性分析', fontsize=16, fontweight='bold')
        
        # 形成能分布
        axes[0].hist(formation_energies, bins=30, edgecolor='black', alpha=0.7, color='lightblue')
        axes[0].axvline(x=0.0, color='red', linestyle='--', linewidth=2, label='稳定阈值 (0 eV)')
        axes[0].set_xlabel('形成能 (eV/atom)')
        axes[0].set_ylabel('频数')
        axes[0].set_title('形成能分布')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Hull能量分布
        axes[1].hist(hull_energies, bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
        axes[1].axvline(x=0.1, color='red', linestyle='--', linewidth=2, label='稳定阈值 (0.1 eV)')
        axes[1].set_xlabel('Hull能量 (eV/atom)')
        axes[1].set_ylabel('频数')
        axes[1].set_title('Hull能量分布')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 稳定性评分分布
        axes[2].hist(stability_scores, bins=30, edgecolor='black', alpha=0.7, color='lightcoral')
        axes[2].axvline(x=0.8, color='red', linestyle='--', linewidth=2, label='高稳定性阈值 (0.8)')
        axes[2].set_xlabel('稳定性评分')
        axes[2].set_ylabel('频数')
        axes[2].set_title('稳定性评分分布')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"稳定性曲线已保存到: {save_path_str}")
    
    def plot_stability_vs_her(self,
                               stability_scores: List[float],
                               her_scores: List[float],
                               save_path: Optional[str] = None):
        """
        绘制稳定性vs HER活性散点图
        
        Args:
            stability_scores: 稳定性评分列表
            her_scores: HER评分列表
            save_path: 保存路径
        """
        if save_path is None:
            save_path = self.output_dir / "stability_vs_her.png"
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(stability_scores, her_scores, 
                           c=range(len(stability_scores)), 
                           cmap='viridis', s=50, alpha=0.6)
        
        # 标记高稳定性高HER活性区域
        ax.axvspan(0.8, 1.0, alpha=0.2, color='green', label='高稳定性区域')
        ax.axhspan(0.8, 1.0, alpha=0.2, color='blue', label='高HER活性区域')
        
        ax.set_xlabel('稳定性评分', fontsize=12)
        ax.set_ylabel('HER评分', fontsize=12)
        ax.set_title('稳定性 vs HER活性', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 添加颜色条
        plt.colorbar(scatter, label='材料索引')
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"稳定性vs HER活性图已保存到: {save_path_str}")


class StructureVisualizer:
    """结构可视化器"""
    
    def __init__(self, output_dir: str = "results"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 元素颜色映射
        self.element_colors = {
            'H': 'white', 'C': 'gray', 'N': 'blue', 'O': 'red',
            'Si': 'darkgray', 'S': 'yellow', 'Se': 'orange', 'Te': 'purple',
            'P': 'pink', 'Mo': 'cyan', 'W': 'darkblue', 'V': 'lightblue',
            'Nb': 'darkcyan', 'Ta': 'navy', 'Ti': 'silver', 'Zr': 'lightgray',
            'Hf': 'darkgray', 'Ni': 'green', 'Co': 'darkgreen', 'Fe': 'brown'
        }
        
        # 元素大小映射
        self.element_sizes = {
            'H': 20, 'C': 40, 'N': 35, 'O': 35,
            'Si': 50, 'S': 45, 'Se': 50, 'Te': 55,
            'P': 40, 'Mo': 60, 'W': 60, 'V': 55,
            'Nb': 55, 'Ta': 55, 'Ti': 50, 'Zr': 55,
            'Hf': 55, 'Ni': 45, 'Co': 45, 'Fe': 45
        }
    
    def plot_structure(self,
                      structure: Structure,
                      title: str = "材料结构",
                      save_path: Optional[str] = None):
        """
        绘制材料结构
        
        Args:
            structure: 晶体结构
            title: 标题
            save_path: 保存路径
        """
        if save_path is None:
            formula = structure.composition.reduced_formula
            save_path = self.output_dir / f"structure_{formula}.png"
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # 获取原子位置
        cart_coords = structure.cart_coords
        elements = [site.specie.symbol for site in structure]
        
        # 绘制原子
        for i, (coord, elem) in enumerate(zip(cart_coords, elements)):
            color = self.element_colors.get(elem, 'gray')
            size = self.element_sizes.get(elem, 40)
            
            ax.scatter(coord[0], coord[1], coord[2],
                      c=color, s=size, alpha=0.8, edgecolors='black')
            
            # 添加元素标签
            ax.text(coord[0], coord[1], coord[2], elem,
                   fontsize=8, ha='center')
        
        # 绘制键
        for i in range(len(structure)):
            for j in range(i + 1, len(structure)):
                dist = structure.get_distance(i, j)
                if dist < 3.0:  # 键长阈值
                    coord_i = cart_coords[i]
                    coord_j = cart_coords[j]
                    ax.plot([coord_i[0], coord_j[0]],
                           [coord_i[1], coord_j[1]],
                           [coord_i[2], coord_j[2]],
                           'k-', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('X (Å)')
        ax.set_ylabel('Y (Å)')
        ax.set_zlabel('Z (Å)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"结构图已保存到: {save_path_str}")
    
    def plot_multiple_structures(self,
                                 structures: List[Structure],
                                 titles: Optional[List[str]] = None,
                                 save_path: Optional[str] = None):
        """
        绘制多个材料结构
        
        Args:
            structures: 结构列表
            titles: 标题列表
            save_path: 保存路径
        """
        if save_path is None:
            save_path = self.output_dir / "generated_structures.png"
        
        if titles is None:
            titles = [f"结构 {i+1}" for i in range(len(structures))]
        
        n_structures = len(structures)
        n_cols = min(4, n_structures)
        n_rows = (n_structures + n_cols - 1) // n_cols
        
        fig = plt.figure(figsize=(5 * n_cols, 5 * n_rows))
        
        for idx, (structure, title) in enumerate(zip(structures, titles)):
            ax = fig.add_subplot(n_rows, n_cols, idx + 1, projection='3d')
            
            # 获取原子位置
            cart_coords = structure.cart_coords
            elements = [site.specie.symbol for site in structure]
            
            # 绘制原子
            for coord, elem in zip(cart_coords, elements):
                color = self.element_colors.get(elem, 'gray')
                size = self.element_sizes.get(elem, 40)
                
                ax.scatter(coord[0], coord[1], coord[2],
                          c=color, s=size, alpha=0.8, edgecolors='black')
            
            # 绘制键
            for i in range(len(structure)):
                for j in range(i + 1, len(structure)):
                    dist = structure.get_distance(i, j)
                    if dist < 3.0:
                        coord_i = cart_coords[i]
                        coord_j = cart_coords[j]
                        ax.plot([coord_i[0], coord_j[0]],
                               [coord_i[1], coord_j[1]],
                               [coord_i[2], coord_j[2]],
                               'k-', linewidth=1, alpha=0.5)
            
            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_xlabel('X (Å)')
            ax.set_ylabel('Y (Å)')
            ax.set_zlabel('Z (Å)')
        
        plt.tight_layout()
        
        # 确保save_path是字符串
        if hasattr(save_path, 'as_posix'):
            save_path_str = save_path.as_posix()
        else:
            save_path_str = str(save_path)
            
        plt.savefig(save_path_str, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"多结构图已保存到: {save_path_str}")


class ComprehensiveVisualizer:
    """综合可视化器"""
    
    def __init__(self, output_dir: str = "results"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.loss_viz = LossVisualizer(output_dir)
        self.her_viz = HERPerformanceVisualizer(output_dir)
        self.stability_viz = StabilityVisualizer(output_dir)
        self.structure_viz = StructureVisualizer(output_dir)
    
    def plot_comprehensive_analysis(self,
                                    analysis_results: List[Dict],
                                    structures: Optional[List[Structure]] = None):
        """
        综合分析可视化
        
        Args:
            analysis_results: 分析结果列表
            structures: 结构列表（可选）
        """
        if not matplotlib_available:
            print("Matplotlib不可用，跳过可视化")
            return
            
        # 提取数据
        delta_g_h_values = [r['her_performance']['delta_g_h'] for r in analysis_results]
        overpotentials = [r['her_performance']['overpotential'] for r in analysis_results]
        formation_energies = [r['stability']['formation_energy'] for r in analysis_results]
        hull_energies = [r['stability']['hull_energy'] for r in analysis_results]
        stability_scores = [r['stability']['stability_score'] for r in analysis_results]
        her_scores = [r['her_performance']['her_score'] for r in analysis_results]
        synthesis_scores = [r['synthesis']['synthesis_score'] for r in analysis_results]
        
        # 绘制HER性能图
        self.her_viz.plot_her_distribution(delta_g_h_values)
        self.her_viz.plot_volcano_plot(delta_g_h_values, overpotentials)
        
        # 绘制稳定性曲线
        self.stability_viz.plot_stability_curve(
            formation_energies, hull_energies, stability_scores
        )
        self.stability_viz.plot_stability_vs_her(stability_scores, her_scores)
        
        # 绘制结构图
        if structures is not None:
            self.structure_viz.plot_multiple_structures(structures[:10])
        
        # 绘制综合雷达图
        self._plot_radar_chart(analysis_results)
    
    def _plot_radar_chart(self, analysis_results: List[Dict]):
        """绘制雷达图"""
        n_top = min(10, len(analysis_results))
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        categories = ['HER活性', '稳定性', '合成性']
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        # 绘制前10个材料
        colors = plt.cm.viridis(np.linspace(0, 1, n_top))
        
        for i in range(n_top):
            r = analysis_results[i]
            values = [
                r['her_performance']['her_score'],
                r['stability']['stability_score'],
                r['synthesis']['synthesis_score']
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=r['basic_info']['formula'], color=colors[i])
            ax.fill(angles, values, alpha=0.1, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('材料综合性能雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "radar_chart.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"雷达图已保存到: {self.output_dir / 'radar_chart.png'}")


if __name__ == "__main__":
    # 测试可视化器
    viz = ComprehensiveVisualizer("results/test")
    
    # 生成测试数据
    delta_g_h_values = np.random.normal(0.0, 0.15, 100)
    overpotentials = np.abs(delta_g_h_values)
    formation_energies = np.random.normal(-0.3, 0.2, 100)
    hull_energies = np.abs(formation_energies) + 0.05
    stability_scores = np.clip(0.5 + np.random.normal(0.2, 0.15, 100), 0, 1)
    her_scores = np.exp(-(delta_g_h_values**2) / (2 * 0.1**2))
    
    # 绘制HER性能图
    viz.her_viz.plot_her_distribution(delta_g_h_values.tolist())
    viz.her_viz.plot_volcano_plot(delta_g_h_values.tolist(), overpotentials.tolist())
    
    # 绘制稳定性曲线
    viz.stability_viz.plot_stability_curve(
        formation_energies.tolist(), hull_energies.tolist(), stability_scores.tolist()
    )
    viz.stability_viz.plot_stability_vs_her(stability_scores.tolist(), her_scores.tolist())
    
    # 测试损失曲线
    for epoch in range(100):
        viz.loss_viz.update_loss({
            'total': 1.0 * np.exp(-epoch / 50) + 0.1 * np.random.rand(),
            'noise': 0.8 * np.exp(-epoch / 40) + 0.1 * np.random.rand(),
            'her': 0.5 * np.exp(-epoch / 30) + 0.05 * np.random.rand(),
            'stability': 0.4 * np.exp(-epoch / 35) + 0.05 * np.random.rand(),
            'synthesis': 0.3 * np.exp(-epoch / 45) + 0.05 * np.random.rand()
        })
    
    viz.loss_viz.plot_loss_curve()
    
    print("可视化测试完成！")