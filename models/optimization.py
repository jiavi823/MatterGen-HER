import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.dimensionality import get_dimensionality_larsen
import warnings
warnings.filterwarnings('ignore')


class HEROptimizer:
    """
    HER催化活性优化器
    
    目标：最小化ΔG_H（氢吸附自由能），使其接近0 eV
    """
    
    def __init__(self, 
                 target_delta_g_h: float = 0.0,
                 tolerance: float = 0.1,
                 max_iterations: int = 100):
        """
        初始化HER优化器
        
        Args:
            target_delta_g_h: 目标ΔG_H值（eV）
            tolerance: 容差（eV）
            max_iterations: 最大迭代次数
        """
        self.target_delta_g_h = target_delta_g_h
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        
        # HER活性元素参考数据
        self.her_active_elements = {
            'Pt': {'delta_g_h': 0.00, 'activity': 1.0},
            'Mo': {'delta_g_h': 0.05, 'activity': 0.95},
            'W': {'delta_g_h': 0.08, 'activity': 0.92},
            'Ni': {'delta_g_h': -0.15, 'activity': 0.85},
            'Co': {'delta_g_h': 0.02, 'activity': 0.90},
            'Fe': {'delta_g_h': 0.10, 'activity': 0.88},
            'V': {'delta_g_h': 0.12, 'activity': 0.86},
            'Nb': {'delta_g_h': 0.15, 'activity': 0.82},
            'Ta': {'delta_g_h': 0.18, 'activity': 0.80},
        }
        
        # 修饰元素对HER活性的影响
        self.modifier_elements = {
            'S': {'enhancement': -0.05, 'weight': 0.3},
            'Se': {'enhancement': -0.03, 'weight': 0.25},
            'Te': {'enhancement': -0.02, 'weight': 0.2},
            'P': {'enhancement': -0.04, 'weight': 0.35},
            'N': {'enhancement': -0.02, 'weight': 0.25},
        }
    
    def predict_delta_g_h(self, structure: Structure) -> float:
        """
        预测材料的ΔG_H值
        
        Args:
            structure: 晶体结构
            
        Returns:
            delta_g_h: 预测的ΔG_H值（eV）
        """
        composition = structure.composition
        elements = [str(el) for el in composition.elements]
        fractions = [composition.get_atomic_fraction(el) for el in composition.elements]
        
        # 计算加权平均ΔG_H
        weighted_delta_g_h = 0.0
        total_weight = 0.0
        
        for elem, frac in zip(elements, fractions):
            if elem in self.her_active_elements:
                weight = frac
                weighted_delta_g_h += weight * self.her_active_elements[elem]['delta_g_h']
                total_weight += weight
        
        # 考虑修饰元素的影响
        for elem, frac in zip(elements, fractions):
            if elem in self.modifier_elements:
                modifier = self.modifier_elements[elem]
                weighted_delta_g_h += modifier['enhancement'] * modifier['weight']
        
        # 归一化
        if total_weight > 0:
            weighted_delta_g_h /= total_weight
        else:
            # 如果没有HER活性元素，返回较差的值
            weighted_delta_g_h = 0.5
        
        return weighted_delta_g_h
    
    def calculate_her_score(self, delta_g_h: float) -> float:
        """
        计算HER活性评分
        
        基于火山图原理：ΔG_H越接近0 eV，活性越高
        
        Args:
            delta_g_h: ΔG_H值（eV）
            
        Returns:
            her_score: HER活性评分（0-1）
        """
        # 使用高斯函数模拟火山图
        sigma = self.tolerance
        deviation = abs(delta_g_h - self.target_delta_g_h)
        her_score = np.exp(-(deviation**2) / (2 * sigma**2))
        
        return float(her_score)
    
    def optimize_structure(self, structure: Structure) -> Tuple[Structure, Dict]:
        """
        优化结构以提升HER活性
        
        Args:
            structure: 输入结构
            
        Returns:
            optimized_structure: 优化后的结构
            optimization_info: 优化信息
        """
        initial_delta_g_h = self.predict_delta_g_h(structure)
        initial_score = self.calculate_her_score(initial_delta_g_h)
        
        optimization_info = {
            'initial_delta_g_h': initial_delta_g_h,
            'initial_score': initial_score,
            'iterations': 0,
            'delta_g_h_history': [initial_delta_g_h],
            'score_history': [initial_score]
        }
        
        # 简单优化：调整晶格参数
        optimized_structure = structure.copy()
        
        for iteration in range(self.max_iterations):
            # 微调晶格参数
            scale_factor = 1.0 + np.random.uniform(-0.01, 0.01)
            optimized_structure.scale_lattice(scale_factor)
            
            # 评估
            current_delta_g_h = self.predict_delta_g_h(optimized_structure)
            current_score = self.calculate_her_score(current_delta_g_h)
            
            optimization_info['iterations'] += 1
            optimization_info['delta_g_h_history'].append(current_delta_g_h)
            optimization_info['score_history'].append(current_score)
            
            # 检查是否达到目标
            if abs(current_delta_g_h - self.target_delta_g_h) < self.tolerance:
                break
            
            # 如果没有改善，回退
            if current_score < initial_score:
                optimized_structure.scale_lattice(1.0 / scale_factor)
        
        final_delta_g_h = self.predict_delta_g_h(optimized_structure)
        final_score = self.calculate_her_score(final_delta_g_h)
        
        optimization_info['final_delta_g_h'] = final_delta_g_h
        optimization_info['final_score'] = final_score
        optimization_info['improvement'] = final_score - initial_score
        
        return optimized_structure, optimization_info


class StabilityOptimizer:
    """
    稳定性优化器
    
    目标：最大化材料的热力学和动力学稳定性
    """
    
    def __init__(self,
                 hull_energy_threshold: float = 0.1,
                 formation_energy_threshold: float = 0.0,
                 max_iterations: int = 50):
        """
        初始化稳定性优化器
        
        Args:
            hull_energy_threshold: Hull能量阈值（eV/atom）
            formation_energy_threshold: 形成能阈值（eV/atom）
            max_iterations: 最大迭代次数
        """
        self.hull_energy_threshold = hull_energy_threshold
        self.formation_energy_threshold = formation_energy_threshold
        self.max_iterations = max_iterations
    
    def predict_formation_energy(self, structure: Structure) -> float:
        """
        预测形成能
        
        Args:
            structure: 晶体结构
            
        Returns:
            formation_energy: 形成能（eV/atom）
        """
        # 简化的形成能预测（基于元素组成和结构）
        composition = structure.composition
        num_elements = len(composition.elements)
        
        # 基础形成能（基于元素种类数）
        if num_elements <= 2:
            base_energy = -0.5
        elif num_elements == 3:
            base_energy = -0.3
        else:
            base_energy = 0.1
        
        # 基于密度的修正
        density = structure.density
        density_correction = -0.1 * (density - 4.0) / 1.0
        
        # 基于对称性的修正
        sga = SpacegroupAnalyzer(structure)
        space_group = sga.get_space_group_number()
        symmetry_correction = -0.05 * (space_group / 230.0)
        
        formation_energy = base_energy + density_correction + symmetry_correction
        
        return formation_energy
    
    def predict_hull_energy(self, structure: Structure) -> float:
        """
        预测Hull能量（距离凸包的能量）
        
        Args:
            structure: 晶体结构
            
        Returns:
            hull_energy: Hull能量（eV/atom）
        """
        # 简化的Hull能量预测
        formation_energy = self.predict_formation_energy(structure)
        
        # Hull能量通常比形成能更接近0
        hull_energy = max(0.0, formation_energy + 0.1)
        
        return hull_energy
    
    def calculate_stability_score(self, 
                                 formation_energy: float,
                                 hull_energy: float) -> float:
        """
        计算稳定性评分
        
        Args:
            formation_energy: 形成能（eV/atom）
            hull_energy: Hull能量（eV/atom）
            
        Returns:
            stability_score: 稳定性评分（0-1）
        """
        # 形成能评分（越负越稳定）
        formation_score = np.exp(formation_energy / 0.5)
        
        # Hull能量评分（越接近0越稳定）
        hull_score = np.exp(-hull_energy / 0.1)
        
        # 综合评分
        stability_score = 0.5 * formation_score + 0.5 * hull_score
        
        return float(np.clip(stability_score, 0.0, 1.0))
    
    def optimize_structure(self, structure: Structure) -> Tuple[Structure, Dict]:
        """
        优化结构以提升稳定性
        
        Args:
            structure: 输入结构
            
        Returns:
            optimized_structure: 优化后的结构
            optimization_info: 优化信息
        """
        initial_formation_energy = self.predict_formation_energy(structure)
        initial_hull_energy = self.predict_hull_energy(structure)
        initial_score = self.calculate_stability_score(
            initial_formation_energy, initial_hull_energy
        )
        
        optimization_info = {
            'initial_formation_energy': initial_formation_energy,
            'initial_hull_energy': initial_hull_energy,
            'initial_score': initial_score,
            'iterations': 0,
            'formation_energy_history': [initial_formation_energy],
            'hull_energy_history': [initial_hull_energy],
            'score_history': [initial_score]
        }
        
        optimized_structure = structure.copy()
        
        for iteration in range(self.max_iterations):
            # 微调晶格参数以优化堆积
            scale_factor = 1.0 + np.random.uniform(-0.005, 0.005)
            optimized_structure.scale_lattice(scale_factor)
            
            # 评估
            current_formation_energy = self.predict_formation_energy(optimized_structure)
            current_hull_energy = self.predict_hull_energy(optimized_structure)
            current_score = self.calculate_stability_score(
                current_formation_energy, current_hull_energy
            )
            
            optimization_info['iterations'] += 1
            optimization_info['formation_energy_history'].append(current_formation_energy)
            optimization_info['hull_energy_history'].append(current_hull_energy)
            optimization_info['score_history'].append(current_score)
            
            # 如果没有改善，回退
            if current_score < initial_score:
                optimized_structure.scale_lattice(1.0 / scale_factor)
                break
        
        final_formation_energy = self.predict_formation_energy(optimized_structure)
        final_hull_energy = self.predict_hull_energy(optimized_structure)
        final_score = self.calculate_stability_score(
            final_formation_energy, final_hull_energy
        )
        
        optimization_info['final_formation_energy'] = final_formation_energy
        optimization_info['final_hull_energy'] = final_hull_energy
        optimization_info['final_score'] = final_score
        optimization_info['improvement'] = final_score - initial_score
        
        return optimized_structure, optimization_info


class SynthesisOptimizer:
    """
    合成性优化器
    
    目标：最大化材料的实验可合成性
    """
    
    def __init__(self, max_iterations: int = 50):
        """
        初始化合成性优化器
        
        Args:
            max_iterations: 最大迭代次数
        """
        self.max_iterations = max_iterations
        
        # 易合成元素
        self.easy_synthesis_elements = {
            'C', 'Si', 'Ge', 'Sn', 'Pb',
            'N', 'P', 'As', 'Sb', 'Bi',
            'O', 'S', 'Se', 'Te',
            'F', 'Cl', 'Br', 'I',
            'Al', 'Ga', 'In', 'Tl',
            'Zn', 'Cd', 'Hg'
        }
        
        # 常见合成方法
        self.common_synthesis_methods = {
            'CVD': {'elements': {'C', 'Si', 'Ge', 'Mo', 'W'}, 'score': 0.9},
            'ALD': {'elements': {'Al', 'Ti', 'Zn', 'Hf'}, 'score': 0.85},
            'MBE': {'elements': {'Ga', 'As', 'In', 'Sb'}, 'score': 0.8},
            'Solution': {'elements': {'S', 'Se', 'Te', 'Pb', 'Cd'}, 'score': 0.75},
        }
    
    def calculate_synthesis_score(self, structure: Structure) -> float:
        """
        计算合成性评分
        
        Args:
            structure: 晶体结构
            
        Returns:
            synthesis_score: 合成性评分（0-1）
        """
        composition = structure.composition
        elements = [str(el) for el in composition.elements]
        
        # 基础分
        score = 0.5
        
        # 元素种类奖励
        num_elements = len(elements)
        if num_elements <= 2:
            score += 0.3
        elif num_elements == 3:
            score += 0.1
        else:
            score -= 0.2
        
        # 易合成元素奖励
        easy_count = sum(1 for elem in elements if elem in self.easy_synthesis_elements)
        score += 0.1 * (easy_count / num_elements)
        
        # 合成方法匹配
        method_scores = []
        for method, info in self.common_synthesis_methods.items():
            method_elements = info['elements']
            match_count = sum(1 for elem in elements if elem in method_elements)
            if match_count > 0:
                method_scores.append(info['score'] * (match_count / num_elements))
        
        if method_scores:
            score += max(method_scores) * 0.2
        
        # 2D材料合成性提升
        try:
            dimensionality = get_dimensionality_larsen(structure)
            if dimensionality == 2:
                score += 0.1
        except:
            pass
        
        return float(np.clip(score, 0.0, 1.0))
    
    def optimize_structure(self, structure: Structure) -> Tuple[Structure, Dict]:
        """
        优化结构以提升合成性
        
        Args:
            structure: 输入结构
            
        Returns:
            optimized_structure: 优化后的结构
            optimization_info: 优化信息
        """
        initial_score = self.calculate_synthesis_score(structure)
        
        optimization_info = {
            'initial_score': initial_score,
            'iterations': 0,
            'score_history': [initial_score]
        }
        
        optimized_structure = structure.copy()
        
        for iteration in range(self.max_iterations):
            # 微调晶格参数
            scale_factor = 1.0 + np.random.uniform(-0.005, 0.005)
            optimized_structure.scale_lattice(scale_factor)
            
            # 评估
            current_score = self.calculate_synthesis_score(optimized_structure)
            
            optimization_info['iterations'] += 1
            optimization_info['score_history'].append(current_score)
            
            # 如果没有改善，回退
            if current_score < initial_score:
                optimized_structure.scale_lattice(1.0 / scale_factor)
                break
        
        final_score = self.calculate_synthesis_score(optimized_structure)
        
        optimization_info['final_score'] = final_score
        optimization_info['improvement'] = final_score - initial_score
        
        return optimized_structure, optimization_info


class MultiObjectiveOptimizer:
    """
    多目标优化器
    
    同时优化HER活性、稳定性和合成性
    """
    
    def __init__(self,
                 her_weight: float = 0.4,
                 stability_weight: float = 0.35,
                 synthesis_weight: float = 0.25):
        """
        初始化多目标优化器
        
        Args:
            her_weight: HER活性权重
            stability_weight: 稳定性权重
            synthesis_weight: 合成性权重
        """
        self.her_optimizer = HEROptimizer()
        self.stability_optimizer = StabilityOptimizer()
        self.synthesis_optimizer = SynthesisOptimizer()
        
        self.her_weight = her_weight
        self.stability_weight = stability_weight
        self.synthesis_weight = synthesis_weight
        
        # 归一化权重
        total_weight = her_weight + stability_weight + synthesis_weight
        self.her_weight /= total_weight
        self.stability_weight /= total_weight
        self.synthesis_weight /= total_weight
    
    def optimize_structure(self, structure: Structure) -> Tuple[Structure, Dict]:
        """
        多目标优化
        
        Args:
            structure: 输入结构
            
        Returns:
            optimized_structure: 优化后的结构
            optimization_info: 优化信息
        """
        # 计算初始评分
        initial_delta_g_h = self.her_optimizer.predict_delta_g_h(structure)
        initial_her_score = self.her_optimizer.calculate_her_score(initial_delta_g_h)
        
        initial_formation_energy = self.stability_optimizer.predict_formation_energy(structure)
        initial_hull_energy = self.stability_optimizer.predict_hull_energy(structure)
        initial_stability_score = self.stability_optimizer.calculate_stability_score(
            initial_formation_energy, initial_hull_energy
        )
        
        initial_synthesis_score = self.synthesis_optimizer.calculate_synthesis_score(structure)
        
        initial_overall_score = (
            self.her_weight * initial_her_score +
            self.stability_weight * initial_stability_score +
            self.synthesis_weight * initial_synthesis_score
        )
        
        optimization_info = {
            'initial': {
                'delta_g_h': initial_delta_g_h,
                'her_score': initial_her_score,
                'formation_energy': initial_formation_energy,
                'hull_energy': initial_hull_energy,
                'stability_score': initial_stability_score,
                'synthesis_score': initial_synthesis_score,
                'overall_score': initial_overall_score
            },
            'iterations': 0,
            'score_history': [initial_overall_score]
        }
        
        optimized_structure = structure.copy()
        
        # 迭代优化
        for iteration in range(50):
            # 随机选择优化目标
            target = np.random.choice(['her', 'stability', 'synthesis'])
            
            if target == 'her':
                opt_structure, _ = self.her_optimizer.optimize_structure(optimized_structure)
            elif target == 'stability':
                opt_structure, _ = self.stability_optimizer.optimize_structure(optimized_structure)
            else:
                opt_structure, _ = self.synthesis_optimizer.optimize_structure(optimized_structure)
            
            # 评估综合评分
            current_delta_g_h = self.her_optimizer.predict_delta_g_h(opt_structure)
            current_her_score = self.her_optimizer.calculate_her_score(current_delta_g_h)
            
            current_formation_energy = self.stability_optimizer.predict_formation_energy(opt_structure)
            current_hull_energy = self.stability_optimizer.predict_hull_energy(opt_structure)
            current_stability_score = self.stability_optimizer.calculate_stability_score(
                current_formation_energy, current_hull_energy
            )
            
            current_synthesis_score = self.synthesis_optimizer.calculate_synthesis_score(opt_structure)
            
            current_overall_score = (
                self.her_weight * current_her_score +
                self.stability_weight * current_stability_score +
                self.synthesis_weight * current_synthesis_score
            )
            
            optimization_info['iterations'] += 1
            optimization_info['score_history'].append(current_overall_score)
            
            # 如果有改善，接受
            if current_overall_score > initial_overall_score:
                optimized_structure = opt_structure
                initial_overall_score = current_overall_score
            else:
                break
        
        # 计算最终评分
        final_delta_g_h = self.her_optimizer.predict_delta_g_h(optimized_structure)
        final_her_score = self.her_optimizer.calculate_her_score(final_delta_g_h)
        
        final_formation_energy = self.stability_optimizer.predict_formation_energy(optimized_structure)
        final_hull_energy = self.stability_optimizer.predict_hull_energy(optimized_structure)
        final_stability_score = self.stability_optimizer.calculate_stability_score(
            final_formation_energy, final_hull_energy
        )
        
        final_synthesis_score = self.synthesis_optimizer.calculate_synthesis_score(optimized_structure)
        
        final_overall_score = (
            self.her_weight * final_her_score +
            self.stability_weight * final_stability_score +
            self.synthesis_weight * final_synthesis_score
        )
        
        optimization_info['final'] = {
            'delta_g_h': final_delta_g_h,
            'her_score': final_her_score,
            'formation_energy': final_formation_energy,
            'hull_energy': final_hull_energy,
            'stability_score': final_stability_score,
            'synthesis_score': final_synthesis_score,
            'overall_score': final_overall_score
        }
        
        optimization_info['improvement'] = final_overall_score - optimization_info['initial']['overall_score']
        
        return optimized_structure, optimization_info


if __name__ == "__main__":
    # 测试优化器
    from pymatgen.core import Structure, Lattice
    
    # 创建测试结构
    lattice = Lattice.cubic(5.0)
    species = ['Mo', 'S', 'S']
    coords = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]]
    structure = Structure(lattice, species, coords)
    
    # 测试HER优化器
    her_optimizer = HEROptimizer()
    her_opt_structure, her_info = her_optimizer.optimize_structure(structure)
    print(f"HER优化: ΔG_H {her_info['initial_delta_g_h']:.3f} → {her_info['final_delta_g_h']:.3f} eV")
    print(f"HER评分: {her_info['initial_score']:.3f} → {her_info['final_score']:.3f}")
    
    # 测试稳定性优化器
    stability_optimizer = StabilityOptimizer()
    stab_opt_structure, stab_info = stability_optimizer.optimize_structure(structure)
    print(f"稳定性优化: {stab_info['initial_score']:.3f} → {stab_info['final_score']:.3f}")
    
    # 测试合成性优化器
    synthesis_optimizer = SynthesisOptimizer()
    synth_opt_structure, synth_info = synthesis_optimizer.optimize_structure(structure)
    print(f"合成性优化: {synth_info['initial_score']:.3f} → {synth_info['final_score']:.3f}")
    
    # 测试多目标优化器
    multi_optimizer = MultiObjectiveOptimizer()
    multi_opt_structure, multi_info = multi_optimizer.optimize_structure(structure)
    print(f"多目标优化: {multi_info['initial']['overall_score']:.3f} → {multi_info['final']['overall_score']:.3f}")
    print(f"  HER: {multi_info['initial']['her_score']:.3f} → {multi_info['final']['her_score']:.3f}")
    print(f"  稳定性: {multi_info['initial']['stability_score']:.3f} → {multi_info['final']['stability_score']:.3f}")
    print(f"  合成性: {multi_info['initial']['synthesis_score']:.3f} → {multi_info['final']['synthesis_score']:.3f}")