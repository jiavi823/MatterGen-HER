import torch
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from models.diffusion_model import HERConditionedDiffusionModel
from models.structure_generator import MaterialStructureGenerator, HEROptimizedGenerator
from models.optimization import MultiObjectiveOptimizer
from dataset.material_dataset import MaterialDataModule
from utils.geo_utils import MaterialAnalyzer
from utils.vis import ComprehensiveVisualizer


class MaterialGeneratorTester:
    """
    材料生成测试器
    
    功能：
    1. 加载训练好的模型
    2. 生成新材料
    3. 评估生成材料的性能
    4. 保存结果和可视化
    """
    
    def __init__(self,
                 model_path: str,
                 element_list: list,
                 device: str = 'cpu',
                 output_dir: str = "results"):
        """
        初始化测试器
        
        Args:
            model_path: 模型路径
            element_list: 元素列表
            device: 计算设备
            output_dir: 输出目录
        """
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 创建生成器
        self.generator = MaterialStructureGenerator(
            model=self.model,
            element_list=element_list,
            device=device
        )
        
        self.her_generator = HEROptimizedGenerator(
            model=self.model,
            element_list=element_list,
            device=device
        )
        
        # 创建优化器
        self.optimizer = MultiObjectiveOptimizer()
        
        # 创建分析器
        self.analyzer = MaterialAnalyzer()
        
        # 创建可视化器
        self.visualizer = ComprehensiveVisualizer(str(self.output_dir))
    
    def _load_model(self, model_path: str) -> HERConditionedDiffusionModel:
        """
        加载模型
        
        Args:
            model_path: 模型路径
            
        Returns:
            model: 加载的模型
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 创建模型
        model = HERConditionedDiffusionModel(
            node_dim=128,
            edge_dim=64,
            hidden_dim=256,
            num_layers=6,
            num_timesteps=1000
        )
        
        # 加载权重
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(self.device)
        model.eval()
        
        print(f"已加载模型: {model_path}")
        
        return model
    
    def generate_materials(self,
                          num_samples: int = 100,
                          num_atoms: int = 20,
                          target_her: float = 0.0,
                          target_stability: float = 1.0,
                          target_synthesis: float = 1.0,
                          use_her_generator: bool = True) -> list:
        """
        生成材料
        
        Args:
            num_samples: 生成数量
            num_atoms: 每个结构的原子数
            target_her: 目标HER活性
            target_stability: 目标稳定性
            target_synthesis: 目标合成性
            use_her_generator: 是否使用HER优化生成器
            
        Returns:
            structures: 生成的结构列表
        """
        print(f"\n生成 {num_samples} 个材料...")
        print(f"目标HER活性: {target_her:.3f} eV")
        print(f"目标稳定性: {target_stability:.3f}")
        print(f"目标合成性: {target_synthesis:.3f}")
        
        # 选择生成器
        generator = self.her_generator if use_her_generator else self.generator
        
        # 生成材料
        structures, file_paths = generator.generate_and_save(
            num_samples=num_samples,
            num_atoms=num_atoms,
            output_dir=str(self.output_dir / "generated_structures"),
            target_her=target_her,
            target_stability=target_stability,
            target_synthesis=target_synthesis
        )
        
        print(f"成功生成 {len(structures)} 个结构")
        
        return structures
    
    def evaluate_materials(self, structures: list) -> list:
        """
        评估材料性能
        
        Args:
            structures: 结构列表
            
        Returns:
            analysis_results: 分析结果列表
        """
        print(f"\n评估 {len(structures)} 个材料的性能...")
        
        analysis_results = []
        
        for i, structure in enumerate(tqdm(structures, desc="评估材料")):
            try:
                # 分析材料
                analysis = self.analyzer.analyze_material(structure)
                
                # 添加文件信息
                analysis['file_path'] = f"generated_structures/generated_{i+1:04d}.cif"
                
                analysis_results.append(analysis)
            except Exception as e:
                print(f"评估材料 {i+1} 失败: {e}")
                continue
        
        print(f"成功评估 {len(analysis_results)} 个材料")
        
        return analysis_results
    
    def optimize_materials(self, structures: list) -> tuple:
        """
        优化材料
        
        Args:
            structures: 结构列表
            
        Returns:
            optimized_structures: 优化后的结构列表
            optimization_results: 优化结果列表
        """
        print(f"\n优化 {len(structures)} 个材料...")
        
        optimized_structures = []
        optimization_results = []
        
        for i, structure in enumerate(tqdm(structures, desc="优化材料")):
            try:
                # 多目标优化
                opt_structure, opt_info = self.optimizer.optimize_structure(structure)
                
                optimized_structures.append(opt_structure)
                optimization_results.append(opt_info)
            except Exception as e:
                print(f"优化材料 {i+1} 失败: {e}")
                optimized_structures.append(structure)
                optimization_results.append({'improvement': 0.0})
        
        print(f"成功优化 {len(optimized_structures)} 个材料")
        
        return optimized_structures, optimization_results
    
    def save_results(self, analysis_results: list, optimization_results: list = None):
        """
        保存结果
        
        Args:
            analysis_results: 分析结果列表
            optimization_results: 优化结果列表
        """
        # 转换为DataFrame
        results_data = []
        
        for i, (analysis, opt_info) in enumerate(zip(analysis_results, optimization_results or [None]*len(analysis_results))):
            result = {
                'material_id': i + 1,
                'formula': analysis['basic_info']['formula'],
                'elements': ', '.join(analysis['basic_info']['elements']),
                'num_elements': analysis['basic_info']['num_elements'],
                'space_group': analysis['basic_info']['space_group'],
                'crystal_system': analysis['basic_info']['crystal_system'],
                'dimensionality': analysis['basic_info']['dimensionality'],
                'delta_g_h': analysis['her_performance']['delta_g_h'],
                'her_score': analysis['her_performance']['her_score'],
                'overpotential': analysis['her_performance']['overpotential'],
                'activity_class': analysis['her_performance']['activity_class'],
                'is_her_active': analysis['her_performance']['is_her_active'],
                'formation_energy': analysis['stability']['formation_energy'],
                'hull_energy': analysis['stability']['hull_energy'],
                'stability_score': analysis['stability']['stability_score'],
                'synthesis_score': analysis['synthesis']['synthesis_score'],
                'recommended_methods': ', '.join(analysis['synthesis']['recommended_methods']),
                'overall_score': analysis['overall']['overall_score']
            }
            
            if opt_info is not None:
                result['optimization_improvement'] = opt_info.get('improvement', 0.0)
            
            results_data.append(result)
        
        df = pd.DataFrame(results_data)
        
        # 保存CSV
        csv_path = self.output_dir / "evaluation_results.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"评估结果已保存到: {csv_path}")
        
        # 保存JSON
        json_path = self.output_dir / "evaluation_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        print(f"详细结果已保存到: {json_path}")
        
        return df
    
    def generate_report(self, df: pd.DataFrame):
        """
        生成报告
        
        Args:
            df: 结果DataFrame
        """
        print("\n" + "="*50)
        print("材料生成与评估报告")
        print("="*50)
        
        # 基本统计
        print(f"\n总生成材料数: {len(df)}")
        print(f"HER活性材料数: {df['is_her_active'].sum()} ({df['is_her_active'].mean()*100:.1f}%)")
        
        # HER性能统计
        print(f"\n=== HER性能统计 ===")
        print(f"平均ΔG_H: {df['delta_g_h'].mean():.3f} ± {df['delta_g_h'].std():.3f} eV")
        print(f"平均HER评分: {df['her_score'].mean():.3f} ± {df['her_score'].std():.3f}")
        print(f"平均过电位: {df['overpotential'].mean():.3f} ± {df['overpotential'].std():.3f} V")
        print(f"最优ΔG_H: {df['delta_g_h'].min():.3f} eV")
        print(f"最优HER评分: {df['her_score'].max():.3f}")
        
        # 活性等级分布
        print(f"\n活性等级分布:")
        activity_counts = df['activity_class'].value_counts()
        for activity_class, count in activity_counts.items():
            print(f"  {activity_class}: {count} ({count/len(df)*100:.1f}%)")
        
        # 稳定性统计
        print(f"\n=== 稳定性统计 ===")
        print(f"平均形成能: {df['formation_energy'].mean():.3f} ± {df['formation_energy'].std():.3f} eV/atom")
        print(f"平均Hull能量: {df['hull_energy'].mean():.3f} ± {df['hull_energy'].std():.3f} eV/atom")
        print(f"平均稳定性评分: {df['stability_score'].mean():.3f} ± {df['stability_score'].std():.3f}")
        print(f"高稳定性材料数 (score>0.8): {(df['stability_score']>0.8).sum()}")
        
        # 合成性统计
        print(f"\n=== 合成性统计 ===")
        print(f"平均合成性评分: {df['synthesis_score'].mean():.3f} ± {df['synthesis_score'].std():.3f}")
        print(f"高合成性材料数 (score>0.8): {(df['synthesis_score']>0.8).sum()}")
        
        # 综合评分统计
        print(f"\n=== 综合评分统计 ===")
        print(f"平均综合评分: {df['overall_score'].mean():.3f} ± {df['overall_score'].std():.3f}")
        print(f"最高综合评分: {df['overall_score'].max():.3f}")
        
        # Top 10材料
        print(f"\n=== Top 10 材料 ===")
        top10 = df.nlargest(10, 'overall_score')
        for i, row in enumerate(top10.itertuples(), 1):
            print(f"{i:2d}. {row.formula:15s} | "
                  f"HER: {row.her_score:.3f} | "
                  f"稳定: {row.stability_score:.3f} | "
                  f"合成: {row.synthesis_score:.3f} | "
                  f"综合: {row.overall_score:.3f}")
        
        # 保存报告
        report_path = self.output_dir / "generation_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*50 + "\n")
            f.write("材料生成与评估报告\n")
            f.write("="*50 + "\n\n")
            
            f.write(f"总生成材料数: {len(df)}\n")
            f.write(f"HER活性材料数: {df['is_her_active'].sum()} ({df['is_her_active'].mean()*100:.1f}%)\n\n")
            
            f.write("=== HER性能统计 ===\n")
            f.write(f"平均ΔG_H: {df['delta_g_h'].mean():.3f} ± {df['delta_g_h'].std():.3f} eV\n")
            f.write(f"平均HER评分: {df['her_score'].mean():.3f} ± {df['her_score'].std():.3f}\n")
            f.write(f"最优ΔG_H: {df['delta_g_h'].min():.3f} eV\n")
            f.write(f"最优HER评分: {df['her_score'].max():.3f}\n\n")
            
            f.write("=== 稳定性统计 ===\n")
            f.write(f"平均形成能: {df['formation_energy'].mean():.3f} ± {df['formation_energy'].std():.3f} eV/atom\n")
            f.write(f"平均Hull能量: {df['hull_energy'].mean():.3f} ± {df['hull_energy'].std():.3f} eV/atom\n")
            f.write(f"平均稳定性评分: {df['stability_score'].mean():.3f} ± {df['stability_score'].std():.3f}\n\n")
            
            f.write("=== 合成性统计 ===\n")
            f.write(f"平均合成性评分: {df['synthesis_score'].mean():.3f} ± {df['synthesis_score'].std():.3f}\n\n")
            
            f.write("=== Top 10 材料 ===\n")
            for i, row in enumerate(top10.itertuples(), 1):
                f.write(f"{i:2d}. {row.formula:15s} | "
                       f"HER: {row.her_score:.3f} | "
                       f"稳定: {row.stability_score:.3f} | "
                       f"合成: {row.synthesis_score:.3f} | "
                       f"综合: {row.overall_score:.3f}\n")
        
        print(f"\n报告已保存到: {report_path}")
    
    def visualize_results(self, analysis_results: list, structures: list = None):
        """
        可视化结果
        
        Args:
            analysis_results: 分析结果列表
            structures: 结构列表
        """
        print(f"\n生成可视化图表...")
        
        # 综合可视化
        self.visualizer.plot_comprehensive_analysis(analysis_results, structures)
        
        print(f"可视化图表已保存到: {self.output_dir}")
    
    def run_full_pipeline(self,
                          num_samples: int = 100,
                          num_atoms: int = 20,
                          target_her: float = 0.0,
                          target_stability: float = 1.0,
                          target_synthesis: float = 1.0,
                          optimize: bool = True):
        """
        运行完整流程
        
        Args:
            num_samples: 生成数量
            num_atoms: 每个结构的原子数
            target_her: 目标HER活性
            target_stability: 目标稳定性
            target_synthesis: 目标合成性
            optimize: 是否优化
        """
        print("="*50)
        print("材料生成与评估完整流程")
        print("="*50)
        
        # 1. 生成材料
        structures = self.generate_materials(
            num_samples=num_samples,
            num_atoms=num_atoms,
            target_her=target_her,
            target_stability=target_stability,
            target_synthesis=target_synthesis
        )
        
        # 2. 评估材料
        analysis_results = self.evaluate_materials(structures)
        
        # 3. 优化材料（可选）
        if optimize:
            optimized_structures, optimization_results = self.optimize_materials(structures)
            
            # 评估优化后的材料
            optimized_analysis_results = self.evaluate_materials(optimized_structures)
        else:
            optimized_analysis_results = None
            optimization_results = None
        
        # 4. 保存结果
        df = self.save_results(analysis_results, optimization_results)
        
        # 5. 生成报告
        self.generate_report(df)
        
        # 6. 可视化结果
        self.visualize_results(analysis_results, structures)
        
        print("\n" + "="*50)
        print("流程完成！")
        print("="*50)
        
        return df


def main():
    parser = argparse.ArgumentParser(description="测试材料生成模型")
    
    # 模型参数
    parser.add_argument("--model_path", type=str, default="results/best_model.pt",
                       help="模型路径")
    parser.add_argument("--device", type=str, default="cpu",
                       help="计算设备")
    
    # 生成参数
    parser.add_argument("--num_samples", type=int, default=100,
                       help="生成材料数量")
    parser.add_argument("--num_atoms", type=int, default=20,
                       help="每个结构的原子数")
    parser.add_argument("--target_her", type=float, default=0.0,
                       help="目标HER活性")
    parser.add_argument("--target_stability", type=float, default=1.0,
                       help="目标稳定性")
    parser.add_argument("--target_synthesis", type=float, default=1.0,
                       help="目标合成性")
    
    # 优化参数
    parser.add_argument("--optimize", action="store_true",
                       help="是否优化生成的材料")
    
    # 其他参数
    parser.add_argument("--output_dir", type=str, default="results",
                       help="输出目录")
    
    args = parser.parse_args()
    
    # 元素列表
    element_list = [
        'H', 'C', 'N', 'O', 'Si', 'S', 'Se', 'Te', 'P',
        'Mo', 'W', 'V', 'Nb', 'Ta', 'Ti', 'Zr', 'Hf',
        'Ni', 'Co', 'Fe'
    ]
    
    # 创建测试器
    tester = MaterialGeneratorTester(
        model_path=args.model_path,
        element_list=element_list,
        device=args.device,
        output_dir=args.output_dir
    )
    
    # 运行完整流程
    df = tester.run_full_pipeline(
        num_samples=args.num_samples,
        num_atoms=args.num_atoms,
        target_her=args.target_her,
        target_stability=args.target_stability,
        target_synthesis=args.target_synthesis,
        optimize=args.optimize
    )
    
    print(f"\n结果已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()