import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SGTrans(nn.Module):
    def __init__(self, feat_dim, hidden_dim, theta=0.1):
        super(SGTrans, self).__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.theta = theta  # 关联矩阵阈值

        # 线性层：映射到Q、K、V
        self.q_linear = nn.Linear(feat_dim, hidden_dim)
        self.k_linear = nn.Linear(feat_dim, hidden_dim)
        self.v_linear = nn.Linear(feat_dim, hidden_dim)

    def forward(self, x, adj_matrix):
        """
        :param x: 输入特征矩阵，shape [batch_size, num_nodes, feat_dim]
        :param adj_matrix: 预先计算好的关联矩阵，shape [batch_size, num_nodes, num_nodes]
        :return: 单组学演化后的特征矩阵，shape [batch_size, num_nodes, hidden_dim]
        """
        batch_size, num_nodes, _ = x.shape

        # 关联矩阵阈值化
        adj_matrix = torch.where(adj_matrix > self.theta, adj_matrix, torch.tensor(0.0, device=x.device))

        # 计算Q、K、V
        Q = self.q_linear(x)  # [batch_size, num_nodes, hidden_dim]
        K = self.k_linear(x)
        V = self.v_linear(x)

        # 计算注意力系数
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.hidden_dim)
        # 利用邻接矩阵掩码
        attn_scores = attn_scores.masked_fill(adj_matrix == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 特征更新
        output = torch.matmul(attn_weights, V)
        return output


# 测试代码
if __name__ == "__main__":
    batch_size = 107
    num_brain_nodes = 116
    num_gene_nodes = 45
    feat_dim = 70
    hidden_dim = 70

    # 初始化模型
    sgtrans_brain = SGTrans(feat_dim, hidden_dim)
    sgtrans_gene = SGTrans(feat_dim, hidden_dim)

    # 生成测试数据
    brain_input = torch.randn(batch_size, num_brain_nodes, feat_dim)
    gene_input = torch.randn(batch_size, num_gene_nodes, feat_dim)
    # 预先计算好的关联矩阵
    brain_adj = torch.randn(batch_size, num_brain_nodes, num_brain_nodes)
    gene_adj = torch.randn(batch_size, num_gene_nodes, num_gene_nodes)

    # 前向传播
    brain_output = sgtrans_brain(brain_input, brain_adj)
    gene_output = sgtrans_gene(gene_input, gene_adj)

    print(f"脑区SGTrans输出shape: {brain_output.shape}")  # [107, 116, 70]
    print(f"基因SGTrans输出shape: {gene_output.shape}")    # [107, 45, 70]