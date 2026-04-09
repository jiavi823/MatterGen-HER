import torch
import numpy as np
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from typing import List, Optional, Tuple, Dict
from pathlib import Path
import json
import pickle
from tqdm import tqdm

from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import warnings
warnings.filterwarnings('ignore')


class MaterialDataset(Dataset):
    """
    材料数据集类
    
    功能：
    1. 从CIF文件加载材料结构
    2. 将晶体结构转换为图表示
    3. 计算HER活性、稳定性、合成性标签
    4. 支持数据增强
    """
    
    def __init__(self,
                 root: str,
                 cif_dir: Optional[str] = None,
                 processed_file: Optional[str] = None,
                 transform=None,
                 pre_transform=None,
                 cutoff_radius: float = 8.0,
                 use_cache: bool = True):
        """
        初始化数据集
        
        Args:
            root: 数据集根目录
            cif_dir: CIF文件目录
            processed_file: 处理后的数据文件
            transform: 数据变换
            pre_transform: 预处理变换
            cutoff_radius: 图构建的截断半径
            use_cache: 是否使用缓存
        """
        super().__init__(root, transform, pre_transform)
        
        self.cif_dir = Path(cif_dir) if cif_dir else Path(root) / "cif_files"
        self.processed_file = Path(processed_file) if processed_file else Path(root) / "processed_data.pt"
        self.cutoff_radius = cutoff_radius
        self.use_cache = use_cache
        
        # 加载数据
        self.data_list = self._load_data()
        
        # 元素特征表
        self._init_element_features()
    
    def _init_element_features(self):
        """初始化元素特征表"""
        self.element_features = {}
        
        # 基本元素属性：[电负性, 原子半径, 价电子数, 周期, 族]
        basic_features = {
            'H': [2.20, 0.31, 1, 1, 1],
            'C': [2.55, 0.76, 4, 2, 14],
            'N': [3.04, 0.71, 5, 2, 15],
            'O': [3.44, 0.66, 6, 2, 16],
            'Si': [1.90, 1.11, 4, 3, 14],
            'S': [2.58, 1.05, 6, 3, 16],
            'Se': [2.55, 1.20, 6, 4, 16],
            'Te': [2.10, 1.38, 6, 5, 16],
            'P': [2.19, 1.07, 5, 3, 15],
            'Mo': [2.16, 1.45, 6, 5, 6],
            'W': [2.36, 1.39, 6, 6, 6],
            'V': [1.63, 1.34, 5, 4, 5],
            'Nb': [1.60, 1.46, 5, 5, 5],
            'Ta': [1.50, 1.46, 5, 6, 5],
            'Ti': [1.54, 1.40, 4, 4, 4],
            'Zr': [1.33, 1.55, 4, 5, 4],
            'Hf': [1.30, 1.55, 4, 6, 4],
            'Ni': [1.91, 1.24, 10, 4, 10],
            'Co': [1.88, 1.25, 9, 4, 9],
            'Fe': [1.83, 1.26, 8, 4, 8],
        }
        
        for symbol, features in basic_features.items():
            self.element_features[symbol] = np.array(features, dtype=np.float32)
    
    def _load_data(self) -> List[Data]:
        """加载数据"""
        if self.use_cache and self.processed_file.exists():
            print(f"从缓存加载数据: {self.processed_file}")
            return torch.load(self.processed_file)
        
        # 从CIF文件加载数据
        cif_files = list(self.cif_dir.glob("*.cif"))
        print(f"找到 {len(cif_files)} 个CIF文件")
        
        data_list = []
        
        for cif_file in tqdm(cif_files, desc="处理CIF文件"):
            try:
                data = self._process_cif_file(cif_file)
                if data is not None:
                    data_list.append(data)
            except Exception as e:
                print(f"处理文件 {cif_file} 失败: {e}")
                continue
        
        # 保存到缓存
        if self.use_cache:
            self.processed_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data_list, self.processed_file)
            print(f"数据已缓存到: {self.processed_file}")
        
        return data_list
    
    def _process_cif_file(self, cif_path: Path) -> Optional[Data]:
        """
        处理单个CIF文件
        
        Args:
            cif_path: CIF文件路径
            
        Returns:
            data: 图数据
        """
        # 解析CIF文件
        parser = CifParser(str(cif_path))
        structure = parser.get_structures()[0]
        
        # 转换为图表示
        data = self._structure_to_graph(structure, cif_path.stem)
        
        return data
    
    def _structure_to_graph(self, structure: Structure, material_id: str) -> Data:
        """
        将晶体结构转换为图表示
        
        Args:
            structure: 晶体结构
            material_id: 材料ID
            
        Returns:
            data: 图数据
        """
        # 获取原子信息
        num_atoms = len(structure)
        elements = [site.specie.symbol for site in structure]
        
        # 计算节点特征
        node_features = []
        for i, site in enumerate(structure):
            element = elements[i]
            
            # 基础元素特征
            if element in self.element_features:
                elem_feat = self.element_features[element]
            else:
                elem_feat = np.array([1.0, 1.0, 4.0, 3.0, 14.0], dtype=np.float32)
            
            # 配位环境特征
            neighbors = structure.get_neighbors(site, self.cutoff_radius)
            coord_number = len(neighbors)
            avg_neighbor_dist = np.mean([n[1] for n in neighbors]) if neighbors else 0.0
            
            # 组合特征
            node_feat = np.concatenate([
                elem_feat,
                [coord_number, avg_neighbor_dist]
            ])
            
            node_features.append(node_feat)
        
        node_features = np.array(node_features, dtype=np.float32)
        
        # 构建边
        edge_index = []
        edge_features = []
        
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                dist = structure.get_distance(i, j)
                
                if dist < self.cutoff_radius:
                    edge_index.append([i, j])
                    edge_index.append([j, i])
                    
                    # 边特征
                    edge_feat = np.array([
                        dist,
                        1.0 / (dist + 1e-8),
                        np.exp(-dist)
                    ], dtype=np.float32)
                    
                    edge_features.append(edge_feat)
                    edge_features.append(edge_feat)
        
        if edge_index:
            edge_index = np.array(edge_index, dtype=np.int64).T
            edge_features = np.array(edge_features, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_features = np.zeros((0, 3), dtype=np.float32)
        
        # 计算标签
        labels = self._compute_labels(structure)
        
        # 创建图数据
        data = Data(
            x=torch.from_numpy(node_features),
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_features),
            num_nodes=num_atoms,
            material_id=material_id,
            elements=elements,
            **labels
        )
        
        return data
    
    def _compute_labels(self, structure: Structure) -> Dict:
        """
        计算标签（HER活性、稳定性、合成性）
        
        Args:
            structure: 晶体结构
            
        Returns:
            labels: 标签字典
        """
        # HER活性标签（基于元素组成）
        her_active_elements = {
            'Pt': 0.00, 'Mo': 0.05, 'W': 0.08, 'Ni': -0.15,
            'Co': 0.02, 'Fe': 0.10, 'V': 0.12, 'Nb': 0.15, 'Ta': 0.18
        }
        
        composition = structure.composition
        elements = [str(el) for el in composition.elements]
        fractions = [composition.get_atomic_fraction(el) for el in composition.elements]
        
        # 计算加权平均ΔG_H
        delta_g_h = 0.0
        total_weight = 0.0
        
        for elem, frac in zip(elements, fractions):
            if elem in her_active_elements:
                delta_g_h += frac * her_active_elements[elem]
                total_weight += frac
        
        if total_weight > 0:
            delta_g_h /= total_weight
        else:
            delta_g_h = 0.5
        
        # HER活性评分（火山图）
        her_score = np.exp(-(delta_g_h**2) / (2 * 0.1**2))
        
        # 稳定性标签
        num_elements = len(composition.elements)
        if num_elements <= 2:
            formation_energy = -0.5
        elif num_elements == 3:
            formation_energy = -0.3
        else:
            formation_energy = 0.1
        
        density = structure.density
        formation_energy -= 0.1 * (density - 4.0) / 1.0
        
        hull_energy = max(0.0, formation_energy + 0.1)
        
        stability_score = 0.5 * np.exp(formation_energy / 0.5) + 0.5 * np.exp(-hull_energy / 0.1)
        
        # 合成性标签
        synthesis_score = 0.5
        if num_elements <= 2:
            synthesis_score += 0.3
        elif num_elements == 3:
            synthesis_score += 0.1
        else:
            synthesis_score -= 0.2
        
        # 2D材料提升
        c_length = structure.lattice.c
        ab_avg = (structure.lattice.a + structure.lattice.b) / 2
        c_a_ratio = c_length / ab_avg
        
        if c_a_ratio > 3.0:
            synthesis_score += 0.1
        
        synthesis_score = np.clip(synthesis_score, 0.0, 1.0)
        
        labels = {
            'delta_g_h': torch.tensor(delta_g_h, dtype=torch.float32),
            'her_score': torch.tensor(her_score, dtype=torch.float32),
            'formation_energy': torch.tensor(formation_energy, dtype=torch.float32),
            'hull_energy': torch.tensor(hull_energy, dtype=torch.float32),
            'stability_score': torch.tensor(stability_score, dtype=torch.float32),
            'synthesis_score': torch.tensor(synthesis_score, dtype=torch.float32)
        }
        
        return labels
    
    def len(self) -> int:
        return len(self.data_list)
    
    def get(self, idx: int) -> Data:
        return self.data_list[idx]


class HERMaterialDataset(MaterialDataset):
    """
    HER材料数据集
    
    专门用于HER催化活性预测的数据集
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 过滤HER活性材料
        self._filter_her_materials()
    
    def _filter_her_materials(self):
        """过滤HER活性材料"""
        her_active_data = []
        
        for data in self.data_list:
            if data.her_score > 0.5:  # HER活性阈值
                her_active_data.append(data)
        
        print(f"HER活性材料: {len(her_active_data)}/{len(self.data_list)}")
        self.data_list = her_active_data


class MaterialDataModule:
    """
    材料数据模块
    
    管理训练、验证和测试数据集
    """
    
    def __init__(self,
                 data_dir: str,
                 batch_size: int = 32,
                 num_workers: int = 4,
                 train_split: float = 0.8,
                 val_split: float = 0.1,
                 test_split: float = 0.1,
                 seed: int = 42):
        """
        初始化数据模块
        
        Args:
            data_dir: 数据目录
            batch_size: 批处理大小
            num_workers: 数据加载线程数
            train_split: 训练集比例
            val_split: 验证集比例
            test_split: 测试集比例
            seed: 随机种子
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        
        # 加载数据集
        self.full_dataset = MaterialDataset(
            root=data_dir,
            cif_dir=f"{data_dir}/cif_files",
            processed_file=f"{data_dir}/processed_data.pt"
        )
        
        # 划分数据集
        self._split_dataset()
    
    def _split_dataset(self):
        """划分数据集"""
        np.random.seed(self.seed)
        
        indices = np.arange(len(self.full_dataset))
        np.random.shuffle(indices)
        
        n_total = len(indices)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        self.train_dataset = torch.utils.data.Subset(self.full_dataset, train_indices)
        self.val_dataset = torch.utils.data.Subset(self.full_dataset, val_indices)
        self.test_dataset = torch.utils.data.Subset(self.full_dataset, test_indices)
        
        print(f"数据集划分: 训练={len(self.train_dataset)}, 验证={len(self.val_dataset)}, 测试={len(self.test_dataset)}")
    
    def get_train_loader(self) -> DataLoader:
        """获取训练数据加载器"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_val_loader(self) -> DataLoader:
        """获取验证数据加载器"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_test_loader(self) -> DataLoader:
        """获取测试数据加载器"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )


def create_synthetic_dataset(num_samples: int = 1000,
                           output_dir: str = "dataset/synthetic") -> MaterialDataset:
    """
    创建合成数据集（用于测试）
    
    Args:
        num_samples: 样本数量
        output_dir: 输出目录
        
    Returns:
        dataset: 材料数据集
    """
    from pymatgen.core import Structure, Lattice
    
    output_path = Path(output_dir)
    cif_dir = output_path / "cif_files"
    cif_dir.mkdir(parents=True, exist_ok=True)
    
    # 元素列表
    elements = ['Mo', 'W', 'V', 'Nb', 'Ta', 'S', 'Se', 'Te', 'P', 'N']
    
    print(f"生成 {num_samples} 个合成材料...")
    
    for i in tqdm(range(num_samples)):
        # 随机选择元素
        num_atoms = np.random.randint(10, 30)
        selected_elements = np.random.choice(elements, size=num_atoms)
        
        # 生成晶格
        a = np.random.uniform(3.0, 6.0)
        b = np.random.uniform(3.0, 6.0)
        c = np.random.uniform(10.0, 20.0)  # 2D材料c轴较大
        lattice = Lattice.from_parameters(a, b, c, 90, 90, 90)
        
        # 生成原子位置
        frac_coords = np.random.rand(num_atoms, 3)
        
        # 创建结构
        structure = Structure(lattice, selected_elements, frac_coords)
        
        # 保存CIF文件
        cif_path = cif_dir / f"synthetic_{i+1:04d}.cif"
        from pymatgen.io.cif import CifWriter
        writer = CifWriter(structure)
        writer.write_file(str(cif_path))
    
    print(f"合成数据集已保存到: {output_dir}")
    
    # 创建数据集
    dataset = MaterialDataset(
        root=str(output_dir),
        cif_dir=str(cif_dir),
        processed_file=str(output_path / "processed_data.pt")
    )
    
    return dataset


if __name__ == "__main__":
    # 创建合成数据集
    dataset = create_synthetic_dataset(num_samples=100, output_dir="dataset/synthetic")
    
    print(f"数据集大小: {len(dataset)}")
    
    # 测试数据加载
    data = dataset[0]
    print(f"节点特征形状: {data.x.shape}")
    print(f"边索引形状: {data.edge_index.shape}")
    print(f"边特征形状: {data.edge_attr.shape}")
    print(f"HER评分: {data.her_score:.3f}")
    print(f"稳定性评分: {data.stability_score:.3f}")
    print(f"合成性评分: {data.synthesis_score:.3f}")
    
    # 创建数据模块
    data_module = MaterialDataModule(
        data_dir="dataset/synthetic",
        batch_size=16,
        num_workers=0
    )
    
    # 测试数据加载器
    train_loader = data_module.get_train_loader()
    batch = next(iter(train_loader))
    
    print(f"\n批次数据:")
    print(f"批次大小: {batch.num_graphs}")
    print(f"总节点数: {batch.x.shape[0]}")
    print(f"总边数: {batch.edge_index.shape[1]}")
    print(f"HER评分: {batch.her_score}")
    print(f"稳定性评分: {batch.stability_score}")
    print(f"合成性评分: {batch.synthesis_score}")