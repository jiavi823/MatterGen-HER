import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
from pymatgen.core import Structure, Lattice
from pymatgen.io.cif import CifWriter
from torch_geometric.data import Data, Batch
import warnings
warnings.filterwarnings('ignore')

from models.diffusion_model import HERConditionedDiffusionModel


class MaterialStructureGenerator:
    """
    材料结构生成器
    
    功能：
    1. 使用HER条件化的扩散模型生成材料结构
    2. 支持条件生成（指定HER活性、稳定性、合成性）
    3. 将生成的图表示转换为晶体结构
    4. 保存生成的材料为CIF格式
    """
    
    def __init__(self, 
                 model: HERConditionedDiffusionModel,
                 element_list: List[str],
                 device: str = 'cpu'):
        """
        初始化生成器
        
        Args:
            model: 训练好的扩散模型
            element_list: 可用的元素列表
            device: 计算设备
        """
        self.model = model
        self.element_list = element_list
        self.device = device
        
        # 元素特征映射
        self.element_to_idx = {elem: idx for idx, elem in enumerate(element_list)}
        self.idx_to_element = {idx: elem for elem, idx in self.element_to_idx.items()}
        
        # 原子序数
        self.atomic_numbers = self._get_atomic_numbers()
        
        self.model.to(device)
        self.model.eval()
    
    def _get_atomic_numbers(self) -> Dict[str, int]:
        """获取元素的原子序数"""
        atomic_numbers = {
            'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
            'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
            'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
            'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
            'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
            'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
            'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
            'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
            'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
            'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
            'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
            'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85,
            'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92,
            'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99,
            'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103
        }
        return atomic_numbers
    
    def generate_with_conditions(self,
                                 num_samples: int,
                                 num_atoms: int,
                                 target_her: float = 0.0,
                                 target_stability: float = 1.0,
                                 target_synthesis: float = 1.0,
                                 lattice_params: Optional[Tuple[float, float, float]] = None) -> List[Structure]:
        """
        使用条件生成材料结构
        
        Args:
            num_samples: 生成数量
            num_atoms: 每个结构的原子数
            target_her: 目标HER活性（ΔG_H接近0 eV）
            target_stability: 目标稳定性（0-1）
            target_synthesis: 目标合成性（0-1）
            lattice_params: 晶格参数 (a, b, c)，如果为None则自动生成
            
        Returns:
            structures: 生成的晶体结构列表
        """
        # 创建条件向量
        condition = torch.tensor([
            [target_her, target_stability, target_synthesis]
        ] * num_samples, dtype=torch.float32, device=self.device)
        
        # 生成图表示
        generated_graphs = self._generate_graphs(
            num_samples, num_atoms, condition
        )
        
        # 转换为晶体结构
        structures = []
        for i, graph in enumerate(generated_graphs):
            try:
                structure = self._graph_to_structure(
                    graph, num_atoms, lattice_params
                )
                structures.append(structure)
            except Exception as e:
                print(f"转换第{i}个结构失败: {e}")
                continue
        
        return structures
    
    def _generate_graphs(self,
                         num_samples: int,
                         num_atoms: int,
                         condition: torch.Tensor) -> List[Data]:
        """
        生成图表示
        
        Args:
            num_samples: 生成数量
            num_atoms: 每个图的节点数
            condition: 条件向量
            
        Returns:
            graphs: 生成的图数据列表
        """
        graphs = []
        
        for i in range(num_samples):
            # 随机选择元素
            elements = np.random.choice(self.element_list, size=num_atoms)
            
            # 创建边（基于距离的启发式）
            edge_index, edge_attr = self._create_edges(num_atoms)
            
            # 使用模型采样
            with torch.no_grad():
                edge_index_tensor = torch.tensor(edge_index, dtype=torch.long, device=self.device).t().contiguous()
                edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32, device=self.device)
                
                # 采样节点特征
                x_sampled = self.model.sample(
                    num_samples=1,
                    num_nodes=num_atoms,
                    edge_index=edge_index_tensor,
                    edge_attr=edge_attr_tensor,
                    condition=condition[i:i+1],
                    device=self.device
                )
                
                x_sampled = x_sampled.squeeze(0)
            
            # 创建图数据
            graph = Data(
                x=x_sampled,
                edge_index=edge_index_tensor,
                edge_attr=edge_attr_tensor,
                elements=elements
            )
            
            graphs.append(graph)
        
        return graphs
    
    def _create_edges(self, num_atoms: int, cutoff: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建边（基于随机位置的启发式）
        
        Args:
            num_atoms: 原子数
            cutoff: 截断距离
            
        Returns:
            edge_index: 边索引 [2, num_edges]
            edge_attr: 边特征 [num_edges, edge_dim]
        """
        # 生成随机分数坐标
        frac_coords = np.random.rand(num_atoms, 3)
        
        # 转换为笛卡尔坐标（假设立方晶格）
        lattice = 10.0  # 默认晶格常数
        cart_coords = frac_coords * lattice
        
        # 计算距离矩阵
        edge_list = []
        edge_attr_list = []
        
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                dist = np.linalg.norm(cart_coords[i] - cart_coords[j])
                
                if dist < cutoff:
                    edge_list.append([i, j])
                    edge_list.append([j, i])
                    
                    # 边特征：[距离, 1/距离, exp(-距离)]
                    edge_feat = np.array([
                        dist,
                        1.0 / (dist + 1e-8),
                        np.exp(-dist)
                    ], dtype=np.float32)
                    
                    edge_attr_list.append(edge_feat)
                    edge_attr_list.append(edge_feat)
        
        edge_index = np.array(edge_list, dtype=np.int64).T if edge_list else np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.array(edge_attr_list, dtype=np.float32) if edge_attr_list else np.zeros((0, 3), dtype=np.float32)
        
        return edge_index, edge_attr
    
    def _graph_to_structure(self,
                           graph: Data,
                           num_atoms: int,
                           lattice_params: Optional[Tuple[float, float, float]] = None) -> Structure:
        """
        将图转换为晶体结构
        
        Args:
            graph: 图数据
            num_atoms: 原子数
            lattice_params: 晶格参数
            
        Returns:
            structure: 晶体结构
        """
        # 生成晶格参数
        if lattice_params is None:
            a = np.random.uniform(3.0, 6.0)
            b = np.random.uniform(3.0, 6.0)
            c = np.random.uniform(10.0, 20.0)  # 2D材料c轴较大
        else:
            a, b, c = lattice_params
        
        lattice = Lattice.from_parameters(a, b, c, 90, 90, 90)
        
        # 生成原子位置（基于图特征）
        x = graph.x.cpu().numpy()
        
        # 使用前3个维度作为分数坐标
        frac_coords = x[:, :3]
        frac_coords = np.clip(frac_coords, 0, 1)
        
        # 获取元素
        elements = graph.elements
        
        # 创建结构
        structure = Structure(lattice, elements, frac_coords)
        
        return structure
    
    def save_structures(self,
                       structures: List[Structure],
                       output_dir: str,
                       prefix: str = "generated") -> List[str]:
        """
        保存结构为CIF文件
        
        Args:
            structures: 结构列表
            output_dir: 输出目录
            prefix: 文件名前缀
            
        Returns:
            file_paths: 保存的文件路径列表
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        file_paths = []
        
        for i, structure in enumerate(structures):
            filename = f"{prefix}_{i+1:04d}.cif"
            file_path = output_path / filename
            
            writer = CifWriter(structure)
            writer.write_file(str(file_path))
            
            file_paths.append(str(file_path))
        
        return file_paths
    
    def generate_and_save(self,
                         num_samples: int,
                         num_atoms: int,
                         output_dir: str,
                         target_her: float = 0.0,
                         target_stability: float = 1.0,
                         target_synthesis: float = 1.0,
                         lattice_params: Optional[Tuple[float, float, float]] = None) -> Tuple[List[Structure], List[str]]:
        """
        生成并保存材料结构
        
        Args:
            num_samples: 生成数量
            num_atoms: 每个结构的原子数
            output_dir: 输出目录
            target_her: 目标HER活性
            target_stability: 目标稳定性
            target_synthesis: 目标合成性
            lattice_params: 晶格参数
            
        Returns:
            structures: 生成的结构列表
            file_paths: 保存的文件路径列表
        """
        print(f"生成 {num_samples} 个材料结构...")
        print(f"目标HER活性: {target_her:.3f} eV")
        print(f"目标稳定性: {target_stability:.3f}")
        print(f"目标合成性: {target_synthesis:.3f}")
        
        # 生成结构
        structures = self.generate_with_conditions(
            num_samples=num_samples,
            num_atoms=num_atoms,
            target_her=target_her,
            target_stability=target_stability,
            target_synthesis=target_synthesis,
            lattice_params=lattice_params
        )
        
        print(f"成功生成 {len(structures)} 个结构")
        
        # 保存结构
        file_paths = self.save_structures(structures, output_dir)
        print(f"已保存到: {output_dir}")
        
        return structures, file_paths


class HEROptimizedGenerator(MaterialStructureGenerator):
    """
    HER优化的材料生成器
    
    专门用于生成高HER催化活性的二维材料
    """
    
    def __init__(self, 
                 model: HERConditionedDiffusionModel,
                 element_list: List[str],
                 her_active_elements: List[str] = None,
                 device: str = 'cpu'):
        """
        初始化HER优化生成器
        
        Args:
            model: 训练好的扩散模型
            element_list: 可用的元素列表
            her_active_elements: HER活性元素列表
            device: 计算设备
        """
        super().__init__(model, element_list, device)
        
        # HER活性元素（优先选择）
        self.her_active_elements = her_active_elements or [
            'Mo', 'W', 'V', 'Nb', 'Ta', 'Ti', 'Zr', 'Hf',  # 过渡金属
            'S', 'Se', 'Te',  # 硫属元素
            'P', 'N'  # 非金属
        ]
    
    def _generate_graphs(self,
                         num_samples: int,
                         num_atoms: int,
                         condition: torch.Tensor) -> List[Data]:
        """
        生成图表示（优先使用HER活性元素）
        """
        graphs = []
        
        for i in range(num_samples):
            # 优先选择HER活性元素
            num_her_elements = max(1, num_atoms // 2)
            her_elements = np.random.choice(
                self.her_active_elements, 
                size=num_her_elements
            )
            
            # 剩余元素从完整列表中选择
            remaining_elements = [
                elem for elem in self.element_list 
                if elem not in her_elements
            ]
            
            if len(remaining_elements) > 0:
                other_elements = np.random.choice(
                    remaining_elements,
                    size=num_atoms - num_her_elements
                )
                elements = np.concatenate([her_elements, other_elements])
            else:
                elements = her_elements
            
            # 打乱顺序
            np.random.shuffle(elements)
            
            # 创建边
            edge_index, edge_attr = self._create_edges(num_atoms)
            
            # 使用模型采样
            with torch.no_grad():
                edge_index_tensor = torch.tensor(edge_index, dtype=torch.long, device=self.device).t().contiguous()
                edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32, device=self.device)
                
                x_sampled = self.model.sample(
                    num_samples=1,
                    num_nodes=num_atoms,
                    edge_index=edge_index_tensor,
                    edge_attr=edge_attr_tensor,
                    condition=condition[i:i+1],
                    device=self.device
                )
                
                x_sampled = x_sampled.squeeze(0)
            
            # 创建图数据
            graph = Data(
                x=x_sampled,
                edge_index=edge_index_tensor,
                edge_attr=edge_attr_tensor,
                elements=elements
            )
            
            graphs.append(graph)
        
        return graphs


if __name__ == "__main__":
    # 测试生成器
    from models.diffusion_model import HERConditionedDiffusionModel
    
    # 创建模型
    model = HERConditionedDiffusionModel(
        node_dim=128,
        edge_dim=64,
        hidden_dim=256,
        num_layers=6,
        num_timesteps=1000
    )
    
    # 元素列表
    element_list = ['H', 'C', 'N', 'O', 'Si', 'S', 'Mo', 'W', 'V', 'Nb', 'Ta']
    
    # 创建生成器
    generator = MaterialStructureGenerator(model, element_list, device='cpu')
    
    # 生成材料
    structures, file_paths = generator.generate_and_save(
        num_samples=5,
        num_atoms=20,
        output_dir="results/test_generation",
        target_her=0.0,
        target_stability=1.0,
        target_synthesis=1.0
    )
    
    print(f"生成了 {len(structures)} 个结构")
    print(f"文件路径: {file_paths}")
    
    # 测试HER优化生成器
    her_generator = HEROptimizedGenerator(model, element_list, device='cpu')
    
    her_structures, her_file_paths = her_generator.generate_and_save(
        num_samples=5,
        num_atoms=20,
        output_dir="results/her_generation",
        target_her=0.0,
        target_stability=1.0,
        target_synthesis=1.0
    )
    
    print(f"生成了 {len(her_structures)} 个HER优化结构")
    print(f"文件路径: {her_file_paths}")