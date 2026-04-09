import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.dimensionality import get_dimensionality_larsen
from pymatgen.analysis.local_env import VoronoiNN
import warnings
warnings.filterwarnings('ignore')


class MaterialStabilityCalculator:
    """
    材料稳定性计算器
    
    计算材料的热力学和动力学稳定性
    """
    
    def __init__(self, symprec: float = 0.1, angle_tolerance: float = 5.0):
        """
        初始化稳定性计算器
        
        Args:
            symprec: 对称性精度
            angle_tolerance: 角度容差
        """
        self.symprec = symprec
        self.angle_tolerance = angle_tolerance
    
    def calculate_formation_energy(self, structure: Structure) -> float:
        """
        计算形成能
        
        Args:
            structure: 晶体结构
            
        Returns:
            formation_energy: 形成能（eV/atom）
        """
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
        sga = SpacegroupAnalyzer(structure, symprec=self.symprec, angle_tolerance=self.angle_tolerance)
        space_group = sga.get_space_group_number()
        symmetry_correction = -0.05 * (space_group / 230.0)
        
        # 基于键合的修正
        bond_correction = self._calculate_bond_correction(structure)
        
        formation_energy = base_energy + density_correction + symmetry_correction + bond_correction
        
        return formation_energy
    
    def _calculate_bond_correction(self, structure: Structure) -> float:
        """
        计算键合修正
        
        Args:
            structure: 晶体结构
            
        Returns:
            bond_correction: 键合修正值
        """
        try:
            vnn = VoronoiNN(tol=0.2)
            bond_strengths = []
            
            for i, site in enumerate(structure):
                try:
                    nn_info = vnn.get_nn_info(structure, i)
                    for nn in nn_info:
                        if 'weight' in nn:
                            bond_strengths.append(nn['weight'])
                except:
                    continue
            
            if bond_strengths:
                avg_bond_strength = np.mean(bond_strengths)
                return -0.1 * (avg_bond_strength - 0.5) / 0.5
        except:
            pass
        
        return 0.0
    
    def calculate_hull_energy(self, structure: Structure) -> float:
        """
        计算Hull能量（距离凸包的能量）
        
        Args:
            structure: 晶体结构
            
        Returns:
            hull_energy: Hull能量（eV/atom）
        """
        formation_energy = self.calculate_formation_energy(structure)
        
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
    
    def calculate_elastic_properties(self, structure: Structure) -> Dict[str, float]:
        """
        计算弹性性质（简化版）
        
        Args:
            structure: 晶体结构
            
        Returns:
            elastic_properties: 弹性性质字典
        """
        # 基于晶格参数的简化估计
        lattice = structure.lattice
        volume = structure.volume
        
        # 体积模量估计
        bulk_modulus = 100.0 / (volume / 100.0)  # GPa
        
        # 剪切模量估计
        shear_modulus = 0.6 * bulk_modulus
        
        # 杨氏模量估计
        youngs_modulus = 2.5 * shear_modulus
        
        return {
            'bulk_modulus': float(bulk_modulus),
            'shear_modulus': float(shear_modulus),
            'youngs_modulus': float(youngs_modulus)
        }


class HERPerformanceEvaluator:
    """
    HER性能评估器
    
    评估材料的氢析出反应（HER）催化性能
    """
    
    def __init__(self, target_delta_g_h: float = 0.0, tolerance: float = 0.1):
        """
        初始化HER性能评估器
        
        Args:
            target_delta_g_h: 目标ΔG_H值（eV）
            tolerance: 容差（eV）
        """
        self.target_delta_g_h = target_delta_g_h
        self.tolerance = tolerance
        
        # HER活性元素参考数据
        self.her_active_elements = {
            'Pt': {'delta_g_h': 0.00, 'activity': 1.0, 'overpotential': 0.0},
            'Mo': {'delta_g_h': 0.05, 'activity': 0.95, 'overpotential': 0.15},
            'W': {'delta_g_h': 0.08, 'activity': 0.92, 'overpotential': 0.20},
            'Ni': {'delta_g_h': -0.15, 'activity': 0.85, 'overpotential': 0.25},
            'Co': {'delta_g_h': 0.02, 'activity': 0.90, 'overpotential': 0.30},
            'Fe': {'delta_g_h': 0.10, 'activity': 0.88, 'overpotential': 0.35},
            'V': {'delta_g_h': 0.12, 'activity': 0.86, 'overpotential': 0.40},
            'Nb': {'delta_g_h': 0.15, 'activity': 0.82, 'overpotential': 0.45},
            'Ta': {'delta_g_h': 0.18, 'activity': 0.80, 'overpotential': 0.50},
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
        
        # 基于结构的修正
        structure_correction = self._calculate_structure_correction(structure)
        weighted_delta_g_h += structure_correction
        
        return weighted_delta_g_h
    
    def _calculate_structure_correction(self, structure: Structure) -> float:
        """
        计算结构修正
        
        Args:
            structure: 晶体结构
            
        Returns:
            correction: 结构修正值
        """
        correction = 0.0
        
        # 基于2D特征的修正
        c_length = structure.lattice.c
        ab_avg = (structure.lattice.a + structure.lattice.b) / 2
        c_a_ratio = c_length / ab_avg
        
        if c_a_ratio > 3.0:
            correction -= 0.02  # 2D材料通常HER活性更好
        
        # 基于密度的修正
        density = structure.density
        if density < 4.0:
            correction -= 0.01  # 低密度材料通常HER活性更好
        
        return correction
    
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
    
    def calculate_overpotential(self, delta_g_h: float) -> float:
        """
        计算过电位
        
        Args:
            delta_g_h: ΔG_H值（eV）
            
        Returns:
            overpotential: 过电位（V）
        """
        # 过电位与ΔG_H的关系
        overpotential = abs(delta_g_h)
        
        return float(overpotential)
    
    def evaluate_her_performance(self, structure: Structure) -> Dict[str, float]:
        """
        综合评估HER性能
        
        Args:
            structure: 晶体结构
            
        Returns:
            her_performance: HER性能字典
        """
        delta_g_h = self.predict_delta_g_h(structure)
        her_score = self.calculate_her_score(delta_g_h)
        overpotential = self.calculate_overpotential(delta_g_h)
        
        # 活性等级分类
        if her_score > 0.8:
            activity_class = '超高活性'
        elif her_score > 0.6:
            activity_class = '高活性'
        elif her_score > 0.4:
            activity_class = '中等活性'
        elif her_score > 0.2:
            activity_class = '低活性'
        else:
            activity_class = '很低活性'
        
        return {
            'delta_g_h': delta_g_h,
            'her_score': her_score,
            'overpotential': overpotential,
            'activity_class': activity_class,
            'is_her_active': her_score > 0.5
        }


class SynthesisEvaluator:
    """
    合成性评估器
    
    评估材料的实验可合成性
    """
    
    def __init__(self):
        """初始化合成性评估器"""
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
            'Exfoliation': {'elements': {'C', 'Mo', 'W', 'S', 'Se'}, 'score': 0.7},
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
        
        # 元素种类奖励（不扣分，只奖励简单结构）
        num_elements = len(elements)
        if num_elements <= 2:
            score += 0.2
        elif num_elements <= 4:
            score += 0.1
        # 不再因为元素多而扣分
        
        # HER催化剂常用元素奖励
        her_elements = {'Mo', 'W', 'S', 'Se', 'Te', 'P', 'N', 'C', 'Co', 'Ni', 'Fe', 'V', 'Nb', 'Ta'}
        her_element_count = sum(1 for elem in elements if elem in her_elements)
        if her_element_count > 0:
            score += 0.1 * (her_element_count / num_elements)
        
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
        
        # 2D材料合成性提升（重点奖励）
        try:
            dimensionality = get_dimensionality_larsen(structure)
            if dimensionality == 2:
                score += 0.2  # 提高到0.2
        except:
            pass
        
        # 对称性奖励
        try:
            sga = SpacegroupAnalyzer(structure)
            space_group = sga.get_space_group_number()
            if space_group > 150:
                score += 0.1  # 提高到0.1
        except:
            pass
        
        return float(np.clip(score, 0.0, 1.0))
    
    def predict_synthesis_method(self, structure: Structure) -> List[str]:
        """
        预测合成方法
        
        Args:
            structure: 晶体结构
            
        Returns:
            synthesis_methods: 推荐的合成方法列表
        """
        composition = structure.composition
        elements = [str(el) for el in composition.elements]
        
        recommended_methods = []
        
        for method, info in self.common_synthesis_methods.items():
            method_elements = info['elements']
            match_count = sum(1 for elem in elements if elem in method_elements)
            
            if match_count > 0:
                match_ratio = match_count / len(elements)
                if match_ratio > 0.5:
                    recommended_methods.append(method)
        
        return recommended_methods


class MaterialAnalyzer:
    """
    材料综合分析器
    
    综合分析材料的HER活性、稳定性和合成性
    """
    
    def __init__(self):
        """初始化分析器"""
        self.stability_calculator = MaterialStabilityCalculator()
        self.her_evaluator = HERPerformanceEvaluator()
        self.synthesis_evaluator = SynthesisEvaluator()
    
    def analyze_material(self, structure: Structure) -> Dict:
        """
        综合分析材料
        
        Args:
            structure: 晶体结构
            
        Returns:
            analysis: 分析结果字典
        """
        # 稳定性分析
        formation_energy = self.stability_calculator.calculate_formation_energy(structure)
        hull_energy = self.stability_calculator.calculate_hull_energy(structure)
        stability_score = self.stability_calculator.calculate_stability_score(
            formation_energy, hull_energy
        )
        
        # HER性能分析
        her_performance = self.her_evaluator.evaluate_her_performance(structure)
        
        # 合成性分析
        synthesis_score = self.synthesis_evaluator.calculate_synthesis_score(structure)
        synthesis_methods = self.synthesis_evaluator.predict_synthesis_method(structure)
        
        # 综合评分
        overall_score = (
            0.4 * her_performance['her_score'] +
            0.35 * stability_score +
            0.25 * synthesis_score
        )
        
        # 基本信息
        composition = structure.composition
        formula = composition.reduced_formula
        elements = [str(el) for el in composition.elements]
        
        # 对称性信息
        try:
            sga = SpacegroupAnalyzer(structure)
            space_group = sga.get_space_group_number()
            crystal_system = sga.get_crystal_system()
        except:
            space_group = None
            crystal_system = None
        
        # 维度信息
        try:
            dimensionality = get_dimensionality_larsen(structure)
        except:
            dimensionality = None
        
        return {
            'basic_info': {
                'formula': formula,
                'elements': elements,
                'num_elements': len(elements),
                'space_group': space_group,
                'crystal_system': crystal_system,
                'dimensionality': dimensionality
            },
            'stability': {
                'formation_energy': formation_energy,
                'hull_energy': hull_energy,
                'stability_score': stability_score
            },
            'her_performance': her_performance,
            'synthesis': {
                'synthesis_score': synthesis_score,
                'recommended_methods': synthesis_methods
            },
            'overall': {
                'overall_score': overall_score
            }
        }


if __name__ == "__main__":
    # 测试分析器
    from pymatgen.core import Structure, Lattice
    
    # 创建测试结构
    lattice = Lattice.from_parameters(3.2, 3.2, 15.0, 90, 90, 90)
    species = ['Mo', 'S', 'S']
    coords = [[0, 0, 0.5], [0.5, 0.5, 0.5], [0.5, 0, 0.5]]
    structure = Structure(lattice, species, coords)
    
    # 创建分析器
    analyzer = MaterialAnalyzer()
    
    # 分析材料
    analysis = analyzer.analyze_material(structure)
    
    print("=== 材料分析结果 ===")
    print(f"化学式: {analysis['basic_info']['formula']}")
    print(f"元素: {', '.join(analysis['basic_info']['elements'])}")
    print(f"空间群: {analysis['basic_info']['space_group']}")
    print(f"晶系: {analysis['basic_info']['crystal_system']}")
    print(f"维度: {analysis['basic_info']['dimensionality']}")
    
    print(f"\n=== 稳定性 ===")
    print(f"形成能: {analysis['stability']['formation_energy']:.3f} eV/atom")
    print(f"Hull能量: {analysis['stability']['hull_energy']:.3f} eV/atom")
    print(f"稳定性评分: {analysis['stability']['stability_score']:.3f}")
    
    print(f"\n=== HER性能 ===")
    print(f"ΔG_H: {analysis['her_performance']['delta_g_h']:.3f} eV")
    print(f"HER评分: {analysis['her_performance']['her_score']:.3f}")
    print(f"过电位: {analysis['her_performance']['overpotential']:.3f} V")
    print(f"活性等级: {analysis['her_performance']['activity_class']}")
    
    print(f"\n=== 合成性 ===")
    print(f"合成性评分: {analysis['synthesis']['synthesis_score']:.3f}")
    print(f"推荐方法: {', '.join(analysis['synthesis']['recommended_methods'])}")
    
    print(f"\n=== 综合评分 ===")
    print(f"综合评分: {analysis['overall']['overall_score']:.3f}")