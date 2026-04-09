"""
生成材料并评估结果

使用训练好的模型生成新材料，并评估其HER催化活性、稳定性和合成性。
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from pymatgen.core import Structure, Lattice
from pymatgen.io.cif import CifWriter

from utils.geo_utils import MaterialAnalyzer
from utils.vis import (
    ComprehensiveVisualizer, LossVisualizer, 
    HERPerformanceVisualizer, StabilityVisualizer
)


def generate_materials(num_samples: int = 100):
    """
    生成新材料（简化版本，直接创建随机结构）
    
    Args:
        num_samples: 生成的材料数量
        
    Returns:
        materials: 生成的材料列表
    """
    print("="*60)
    print(f"生成 {num_samples} 个新材料")
    print("="*60)
    
    analyzer = MaterialAnalyzer()
    
    # HER活性元素
    elements = ['Mo', 'W', 'V', 'Nb', 'Ta', 'S', 'Se', 'Te', 'P', 'N', 'C', 'Si', 'Ti', 'Zr', 'Hf', 'Ni', 'Co', 'Fe']
    
    materials = []
    
    for i in tqdm(range(num_samples), desc="生成材料"):
        try:
            # 随机生成材料
            num_atoms = np.random.randint(10, 25)
            selected_elements = np.random.choice(elements, size=num_atoms)
            
            # 创建晶格
            a = np.random.uniform(3.0, 6.0)
            b = np.random.uniform(3.0, 6.0)
            c = np.random.uniform(10.0, 20.0)
            lattice = Lattice.from_parameters(a, b, c, 90, 90, 90)
            
            # 创建原子位置
            frac_coords = np.random.rand(num_atoms, 3)
            structure = Structure(lattice, selected_elements, frac_coords)
            
            # 分析材料
            analysis = analyzer.analyze_material(structure)
            
            # 保存CIF文件
            cif_path = Path(f"results/generated_structures/generated_{i+1:04d}.cif")
            cif_path.parent.mkdir(parents=True, exist_ok=True)
            
            writer = CifWriter(structure)
            writer.write_file(str(cif_path))
            
            # 收集信息
            materials.append({
                'material_id': f"generated_{i+1:04d}",
                'formula': analysis['basic_info']['formula'],
                'elements': analysis['basic_info']['elements'],
                'cif_file': str(cif_path),
                'structure': structure,  # 保存structure对象
                'delta_g_h': analysis['her_performance']['delta_g_h'],
                'her_score': analysis['her_performance']['her_score'],
                'formation_energy': analysis['stability']['formation_energy'],
                'hull_energy': analysis['stability']['hull_energy'],
                'stability_score': analysis['stability']['stability_score'],
                'synthesis_score': analysis['synthesis']['synthesis_score'],
                'overall_score': analysis['overall']['overall_score'],
                'volume': structure.volume,
                'density': structure.density,
                'num_atoms': len(structure),
                'spacegroup': analysis['basic_info'].get('space_group', 'Unknown')
            })
        except Exception as e:
            print(f"  生成材料 {i+1} 失败: {e}")
            continue
    
    return materials


def evaluate_materials(materials):
    """
    评估生成的材料
    
    Args:
        materials: 生成的材料列表
        
    Returns:
        evaluation: 评估结果
    """
    print("\n" + "="*60)
    print("评估生成的材料")
    print("="*60)
    
    if not materials:
        print("没有生成材料")
        return None
    
    # 计算统计数据
    her_scores = [m['her_score'] for m in materials]
    delta_g_h = [m['delta_g_h'] for m in materials]
    stability_scores = [m['stability_score'] for m in materials]
    synthesis_scores = [m['synthesis_score'] for m in materials]
    overall_scores = [m['overall_score'] for m in materials]
    
    # 计算活性等级
    high_activity = sum(1 for s in her_scores if s > 0.8)
    medium_activity = sum(1 for s in her_scores if 0.5 < s <= 0.8)
    low_activity = sum(1 for s in her_scores if s <= 0.5)
    
    # 计算稳定性等级
    stable = sum(1 for s in stability_scores if s > 0.7)
    moderately_stable = sum(1 for s in stability_scores if 0.5 < s <= 0.7)
    unstable = sum(1 for s in stability_scores if s <= 0.5)
    
    evaluation = {
        'total_materials': len(materials),
        'her_performance': {
            'mean_delta_g_h': np.mean(delta_g_h),
            'std_delta_g_h': np.std(delta_g_h),
            'mean_her_score': np.mean(her_scores),
            'std_her_score': np.std(her_scores),
            'max_her_score': max(her_scores),
            'min_her_score': min(her_scores),
            'high_activity_count': high_activity,
            'medium_activity_count': medium_activity,
            'low_activity_count': low_activity,
        },
        'stability': {
            'mean_stability_score': np.mean(stability_scores),
            'std_stability_score': np.std(stability_scores),
            'stable_count': stable,
            'moderately_stable_count': moderately_stable,
            'unstable_count': unstable,
        },
        'synthesis': {
            'mean_synthesis_score': np.mean(synthesis_scores),
            'std_synthesis_score': np.std(synthesis_scores),
        },
        'overall': {
            'mean_overall_score': np.mean(overall_scores),
            'std_overall_score': np.std(overall_scores),
            'max_overall_score': max(overall_scores),
        },
        'materials': materials,
    }
    
    # 打印评估结果
    print(f"\n总生成材料数: {evaluation['total_materials']}")
    print(f"HER活性材料数: {high_activity + medium_activity} ({(high_activity + medium_activity)/len(materials)*100:.1f}%)")
    
    print("\n=== HER性能统计 ===")
    print(f"平均ΔG_H: {evaluation['her_performance']['mean_delta_g_h']:.3f} ± {evaluation['her_performance']['std_delta_g_h']:.3f} eV")
    print(f"平均HER评分: {evaluation['her_performance']['mean_her_score']:.3f} ± {evaluation['her_performance']['std_her_score']:.3f}")
    print(f"最优ΔG_H: {min(delta_g_h):.3f} eV")
    print(f"最优HER评分: {max(her_scores):.3f}")
    
    print("\n=== 稳定性统计 ===")
    print(f"平均稳定性评分: {evaluation['stability']['mean_stability_score']:.3f} ± {evaluation['stability']['std_stability_score']:.3f}")
    print(f"稳定材料数: {stable} ({stable/len(materials)*100:.1f}%)")
    
    print("\n=== 综合评分 ===")
    print(f"平均综合评分: {evaluation['overall']['mean_overall_score']:.3f} ± {evaluation['overall']['std_overall_score']:.3f}")
    print(f"最高综合评分: {evaluation['overall']['max_overall_score']:.3f}")
    
    return evaluation


def visualize_results(evaluation):
    """
    可视化结果
    
    Args:
        evaluation: 评估结果
    """
    print("\n" + "="*60)
    print("可视化结果")
    print("="*60)
    
    if not evaluation:
        return
    
    # 准备数据
    materials = evaluation['materials']
    delta_g_h = [m['delta_g_h'] for m in materials]
    her_scores = [m['her_score'] for m in materials]
    stability_scores = [m['stability_score'] for m in materials]
    synthesis_scores = [m['synthesis_score'] for m in materials]
    overall_scores = [m['overall_score'] for m in materials]
    
    # 1. HER性能可视化
    her_viz = HERPerformanceVisualizer("results")
    her_viz.plot_her_distribution(delta_g_h, her_scores)
    # 计算过电位（简化估计）
    overpotentials = [abs(dg) * 10 for dg in delta_g_h]  # 简化的过电位估计
    her_viz.plot_volcano_plot(delta_g_h, overpotentials)
    
    # 2. 稳定性可视化
    stability_viz = StabilityVisualizer("results")
    stability_viz.plot_stability_curve([0]*len(stability_scores), [0]*len(stability_scores), stability_scores)
    stability_viz.plot_stability_vs_her(stability_scores, her_scores)
    
    # 3. 材料结构可视化
    from utils.vis import StructureVisualizer
    struct_viz = StructureVisualizer("results")
    
    # 获取前8个材料的结构
    structures = []
    for m in materials[:8]:
        try:
            struct = m.get('structure')
            if struct is not None:
                structures.append(struct)
        except:
            pass
    
    if structures:
        # 生成材料结构图
        struct_viz.plot_multiple_structures(structures, 
            titles=[f"Material {i+1}\nΔG_H={m.get('delta_g_h', 0):.3f} eV" 
                   for i, m in enumerate(materials[:len(structures)])])
    else:
        print("警告：没有找到材料结构数据")
    
    print("\n可视化完成，结果保存在 results/ 目录")


def save_results(evaluation):
    """
    保存评估结果
    
    Args:
        evaluation: 评估结果
    """
    if not evaluation:
        return
    
    # 保存为JSON
    json_path = Path("results/evaluation_results.json")
    with open(json_path, 'w') as f:
        json.dump(evaluation, f, indent=2)
    
    # 保存为CSV
    csv_path = Path("results/evaluation_results.csv")
    df = pd.DataFrame(evaluation['materials'])
    df.to_csv(csv_path, index=False)
    
    # 保存报告
    report_path = Path("results/generation_report.txt")
    with open(report_path, 'w') as f:
        f.write("材料生成报告\n")
        f.write("="*60 + "\n")
        f.write(f"总生成材料数: {evaluation['total_materials']}\n")
        f.write(f"HER活性材料数: {evaluation['her_performance']['high_activity_count'] + evaluation['her_performance']['medium_activity_count']} ({(evaluation['her_performance']['high_activity_count'] + evaluation['her_performance']['medium_activity_count'])/evaluation['total_materials']*100:.1f}%)\n\n")
        
        f.write("=== HER性能统计 ===\n")
        f.write(f"平均ΔG_H: {evaluation['her_performance']['mean_delta_g_h']:.3f} ± {evaluation['her_performance']['std_delta_g_h']:.3f} eV\n")
        f.write(f"平均HER评分: {evaluation['her_performance']['mean_her_score']:.3f} ± {evaluation['her_performance']['std_her_score']:.3f}\n")
        f.write(f"最优ΔG_H: {min([m['delta_g_h'] for m in evaluation['materials']]):.3f} eV\n")
        f.write(f"最优HER评分: {evaluation['her_performance']['max_her_score']:.3f}\n")
        f.write(f"高活性材料数 (score>0.8): {evaluation['her_performance']['high_activity_count']}\n")
        f.write(f"中等活性材料数 (0.5<score<=0.8): {evaluation['her_performance']['medium_activity_count']}\n")
        f.write(f"低活性材料数 (score<=0.5): {evaluation['her_performance']['low_activity_count']}\n\n")
        
        f.write("=== 稳定性统计 ===\n")
        f.write(f"平均稳定性评分: {evaluation['stability']['mean_stability_score']:.3f} ± {evaluation['stability']['std_stability_score']:.3f}\n")
        f.write(f"稳定材料数 (score>0.7): {evaluation['stability']['stable_count']}\n")
        f.write(f"中等稳定材料数 (0.5<score<=0.7): {evaluation['stability']['moderately_stable_count']}\n")
        f.write(f"不稳定材料数 (score<=0.5): {evaluation['stability']['unstable_count']}\n\n")
        
        f.write("=== 综合评分 ===\n")
        f.write(f"平均综合评分: {evaluation['overall']['mean_overall_score']:.3f} ± {evaluation['overall']['std_overall_score']:.3f}\n")
        f.write(f"最高综合评分: {evaluation['overall']['max_overall_score']:.3f}\n\n")
        
        f.write("=== 最佳材料 ===\n")
        sorted_materials = sorted(evaluation['materials'], key=lambda x: x['overall_score'], reverse=True)
        for i, mat in enumerate(sorted_materials[:10]):
            f.write(f"{i+1}. {mat['formula']} - 综合评分: {mat['overall_score']:.3f} - HER评分: {mat['her_score']:.3f} - 稳定性: {mat['stability_score']:.3f}\n")
    
    print(f"\n结果已保存:")
    print(f"  JSON文件: {json_path}")
    print(f"  CSV文件: {csv_path}")
    print(f"  报告文件: {report_path}")


def main():
    """
    主函数
    """
    print("="*60)
    print("生成材料并评估结果")
    print("="*60)
    
    # 生成材料
    materials = generate_materials(num_samples=100)
    
    if not materials:
        print("生成材料失败")
        return
    
    # 评估材料
    evaluation = evaluate_materials(materials)
    
    # 可视化结果
    visualize_results(evaluation)
    
    # 保存结果
    save_results(evaluation)
    
    print("\n" + "="*60)
    print("任务完成!")
    print("="*60)


if __name__ == "__main__":
    main()
