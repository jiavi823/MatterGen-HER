import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, List
import numpy as np


class HERConditionedDiffusionModel(nn.Module):
    """
    HER条件化的扩散模型
    
    创新点：
    1. 集成HER催化活性预测（ΔG_H）作为条件
    2. 多任务学习框架同时优化HER活性、稳定性和合成性
    3. 图神经网络结合注意力机制
    """
    
    def __init__(self, 
                 node_dim: int = 128,
                 edge_dim: int = 64,
                 hidden_dim: int = 256,
                 num_layers: int = 6,
                 num_timesteps: int = 1000,
                 condition_dim: int = 32):
        super().__init__()
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps
        self.condition_dim = condition_dim
        
        # 时间嵌入
        self.time_embedding = SinusoidalPositionEmbeddings(hidden_dim)
        
        # 条件嵌入（HER活性、稳定性、合成性）
        self.condition_embedding = nn.Sequential(
            nn.Linear(3, condition_dim),
            nn.ReLU(),
            nn.Linear(condition_dim, condition_dim)
        )
        
        # 图神经网络层
        self.gnn_layers = nn.ModuleList([
            HERGNNLayer(hidden_dim, edge_dim, condition_dim)
            for _ in range(num_layers)
        ])
        
        # 噪声预测网络
        self.noise_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
        
        # HER活性预测头
        self.her_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 稳定性预测头
        self.stability_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 合成性预测头
        self.synthesis_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, 
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                t: torch.Tensor,
                condition: Optional[torch.Tensor] = None,
                batch: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """
        前向传播
        
        Args:
            x: 节点特征 [num_nodes, node_dim]
            edge_index: 边索引 [2, num_edges]
            edge_attr: 边特征 [num_edges, edge_dim]
            t: 时间步 [batch_size]
            condition: 条件向量 [batch_size, 3] (HER活性, 稳定性, 合成性)
            batch: 批次索引 [num_nodes]
            
        Returns:
            predicted_noise: 预测的噪声
            predictions: 各个任务的预测结果
        """
        # 时间嵌入
        t_emb = self.time_embedding(t)
        
        # 条件嵌入
        if condition is not None:
            c_emb = self.condition_embedding(condition)
        else:
            batch_size = batch.max().item() + 1 if batch is not None else 1
            c_emb = torch.zeros(batch_size, self.condition_dim, device=x.device)
        
        # 扩展条件嵌入到每个节点
        if batch is not None:
            c_emb_expanded = c_emb[batch]
        else:
            c_emb_expanded = c_emb.expand(x.size(0), -1)
        
        # 初始特征投影
        h = x
        if h.size(-1) != self.hidden_dim:
            h = F.linear(h, torch.randn(self.hidden_dim, h.size(-1), device=x.device))
        
        # 通过GNN层
        for gnn_layer in self.gnn_layers:
            h = gnn_layer(h, edge_index, edge_attr, t_emb, c_emb_expanded)
        
        # 预测噪声
        predicted_noise = self.noise_predictor(h)
        
        # 预测各个任务
        predictions = {}
        
        if batch is not None:
            # 图级别预测
            graph_emb = global_mean_pool(h, batch)
            
            predictions['her_activity'] = self.her_predictor(graph_emb).squeeze(-1)
            predictions['stability'] = self.stability_predictor(graph_emb).squeeze(-1)
            predictions['synthesis'] = self.synthesis_predictor(graph_emb).squeeze(-1)
        else:
            # 单个图的预测
            graph_emb = h.mean(dim=0, keepdim=True)
            predictions['her_activity'] = self.her_predictor(graph_emb).squeeze(-1)
            predictions['stability'] = self.stability_predictor(graph_emb).squeeze(-1)
            predictions['synthesis'] = self.synthesis_predictor(graph_emb).squeeze(-1)
        
        return predicted_noise, predictions
    
    def sample(self, 
               num_samples: int,
               num_nodes: int,
               edge_index: torch.Tensor,
               edge_attr: torch.Tensor,
               condition: Optional[torch.Tensor] = None,
               device: str = 'cpu') -> torch.Tensor:
        """
        采样生成新的材料结构
        
        Args:
            num_samples: 采样数量
            num_nodes: 节点数量
            edge_index: 边索引
            edge_attr: 边特征
            condition: 条件向量 [num_samples, 3]
            device: 设备
            
        Returns:
            generated_x: 生成的节点特征
        """
        # 从高斯噪声开始
        x = torch.randn(num_samples, num_nodes, self.node_dim, device=device)
        
        # 反向扩散过程
        for t in reversed(range(self.num_timesteps)):
            t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            # 预测噪声
            with torch.no_grad():
                x_flat = x.view(-1, self.node_dim)
                batch_idx = torch.arange(num_samples, device=device).repeat_interleave(num_nodes)
                
                edge_index_expanded = edge_index.repeat(1, num_samples)
                offset = torch.arange(num_samples, device=device) * num_nodes
                edge_index_expanded[0] += offset.repeat(edge_index.size(1) // num_samples)
                edge_index_expanded[1] += offset.repeat(edge_index.size(1) // num_samples)
                
                edge_attr_expanded = edge_attr.repeat(num_samples, 1)
                
                predicted_noise, _ = self.forward(
                    x_flat, edge_index_expanded, edge_attr_expanded, 
                    t_tensor, condition, batch_idx
                )
                
                predicted_noise = predicted_noise.view(num_samples, num_nodes, self.node_dim)
            
            # 去噪步骤
            alpha = self._get_alpha(t)
            alpha_bar = self._get_alpha_bar(t)
            beta = self._get_beta(t)
            
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            
            x = (1 / torch.sqrt(alpha)) * (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * predicted_noise) + torch.sqrt(beta) * noise
        
        return x
    
    def _get_alpha(self, t: int) -> float:
        """计算alpha_t"""
        return 1.0 - self._get_beta(t)
    
    def _get_beta(self, t: int) -> float:
        """计算beta_t（线性调度）"""
        return 0.0001 + 0.02 * t / self.num_timesteps
    
    def _get_alpha_bar(self, t: int) -> float:
        """计算alpha_bar_t"""
        alpha_bar = 1.0
        for i in range(t + 1):
            alpha_bar *= self._get_alpha(i)
        return alpha_bar


class HERGNNLayer(MessagePassing):
    """HER条件化的GNN层"""
    
    def __init__(self, hidden_dim: int, edge_dim: int, condition_dim: int):
        super().__init__(aggr='mean')
        
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.condition_dim = condition_dim
        
        # 消息函数
        self.message_net = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 更新函数
        self.update_net = nn.Sequential(
            nn.Linear(2 * hidden_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, 
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                t_emb: torch.Tensor,
                c_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [num_nodes, hidden_dim]
            edge_index: 边索引 [2, num_edges]
            edge_attr: 边特征 [num_edges, edge_dim]
            t_emb: 时间嵌入 [batch_size, hidden_dim]
            c_emb: 条件嵌入 [num_nodes, condition_dim]
            
        Returns:
            updated_x: 更新后的节点特征
        """
        # 消息传递
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, c_emb=c_emb)
        
        # 更新
        updated_x = self.update_net(torch.cat([x, out, c_emb], dim=-1))
        
        # 残差连接和层归一化
        updated_x = self.layer_norm(updated_x + x)
        
        return updated_x
    
    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: torch.Tensor, c_emb_i: torch.Tensor) -> torch.Tensor:
        """消息函数"""
        message_input = torch.cat([x_i, x_j, edge_attr, c_emb_i], dim=-1)
        return self.message_net(message_input)


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        生成时间嵌入
        
        Args:
            time: 时间步 [batch_size]
            
        Returns:
            embeddings: 时间嵌入 [batch_size, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        
        embeddings = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        
        return embeddings


class MultiTaskLoss(nn.Module):
    """多任务损失函数"""
    
    def __init__(self, 
                 her_weight: float = 1.0,
                 stability_weight: float = 0.8,
                 synthesis_weight: float = 0.6,
                 noise_weight: float = 1.0):
        super().__init__()
        
        self.her_weight = her_weight
        self.stability_weight = stability_weight
        self.synthesis_weight = synthesis_weight
        self.noise_weight = noise_weight
        
        # 自适应权重
        self.log_vars = nn.Parameter(torch.zeros(3))
    
    def forward(self, 
                predicted_noise: torch.Tensor,
                target_noise: torch.Tensor,
                her_pred: torch.Tensor,
                her_target: torch.Tensor,
                stability_pred: torch.Tensor,
                stability_target: torch.Tensor,
                synthesis_pred: torch.Tensor,
                synthesis_target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        计算多任务损失
        
        Args:
            predicted_noise: 预测的噪声
            target_noise: 目标噪声
            her_pred: HER活性预测
            her_target: HER活性目标
            stability_pred: 稳定性预测
            stability_target: 稳定性目标
            synthesis_pred: 合成性预测
            synthesis_target: 合成性目标
            
        Returns:
            total_loss: 总损失
            loss_dict: 各个损失的字典
        """
        # 噪声预测损失（MSE）
        noise_loss = F.mse_loss(predicted_noise, target_noise)
        
        # HER活性损失（MSE，目标接近0 eV）
        her_loss = F.mse_loss(her_pred, her_target)
        
        # 稳定性损失（MSE，目标高稳定性）
        stability_loss = F.mse_loss(stability_pred, stability_target)
        
        # 合成性损失（MSE，目标高合成性）
        synthesis_loss = F.mse_loss(synthesis_pred, synthesis_target)
        
        # 自适应权重
        precision_her = torch.exp(-self.log_vars[0])
        precision_stability = torch.exp(-self.log_vars[1])
        precision_synthesis = torch.exp(-self.log_vars[2])
        
        # 加权损失
        weighted_her_loss = precision_her * her_loss + self.log_vars[0]
        weighted_stability_loss = precision_stability * stability_loss + self.log_vars[1]
        weighted_synthesis_loss = precision_synthesis * synthesis_loss + self.log_vars[2]
        
        # 总损失
        total_loss = (self.noise_weight * noise_loss + 
                     self.her_weight * weighted_her_loss +
                     self.stability_weight * weighted_stability_loss +
                     self.synthesis_weight * weighted_synthesis_loss)
        
        loss_dict = {
            'total': total_loss.item(),
            'noise': noise_loss.item(),
            'her': her_loss.item(),
            'stability': stability_loss.item(),
            'synthesis': synthesis_loss.item()
        }
        
        return total_loss, loss_dict


if __name__ == "__main__":
    # 测试模型
    batch_size = 4
    num_nodes = 20
    num_edges = 60
    node_dim = 128
    edge_dim = 64
    
    # 创建模型
    model = HERConditionedDiffusionModel(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=256,
        num_layers=6,
        num_timesteps=1000
    )
    
    # 创建测试数据
    x = torch.randn(batch_size * num_nodes, node_dim)
    edge_index = torch.randint(0, batch_size * num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, edge_dim)
    t = torch.randint(0, 1000, (batch_size,))
    condition = torch.randn(batch_size, 3)
    batch = torch.arange(batch_size).repeat_interleave(num_nodes)
    
    # 前向传播
    predicted_noise, predictions = model(x, edge_index, edge_attr, t, condition, batch)
    
    print(f"Predicted noise shape: {predicted_noise.shape}")
    print(f"HER activity prediction shape: {predictions['her_activity'].shape}")
    print(f"Stability prediction shape: {predictions['stability'].shape}")
    print(f"Synthesis prediction shape: {predictions['synthesis'].shape}")
    
    # 测试采样
    generated_x = model.sample(
        num_samples=2,
        num_nodes=num_nodes,
        edge_index=edge_index[:2, :20],
        edge_attr=edge_attr[:20],
        condition=condition[:2]
    )
    
    print(f"Generated x shape: {generated_x.shape}")
    
    print("模型测试通过！")