import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MGTrans(nn.Module):
    def __init__(self, feat_dim, hidden_dim, rho=0.1):
        super(MGTrans, self).__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.rho = rho  # 交叉关联矩阵阈值

        # 图卷积层
        self.gcn = nn.Linear(feat_dim, hidden_dim)
        # 跨模态注意力线性层
        self.q_linear_mg = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear_mg = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear_mg = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_brain, x_gene, cross_adj):
        """
        :param x_brain: 脑区特征矩阵 [batch_size, num_brain, feat_dim]
        :param x_gene: 基因特征矩阵 [batch_size, num_gene, feat_dim]
        :param cross_adj: 预先计算好的脑区-基因交叉关联矩阵 [batch_size, num_brain, num_gene]
        :return: 融合后的脑区特征、基因特征
        """
        batch_size, num_brain, _ = x_brain.shape
        _, num_gene, _ = x_gene.shape

        # 交叉关联矩阵阈值化
        cross_adj = torch.where(cross_adj > self.rho, cross_adj, torch.tensor(0.0, device=x_brain.device))

        # 图卷积聚合特征
        brain_gcn = F.relu(self.gcn(x_brain))  # [batch_size, num_brain, hidden_dim]
        gene_gcn = F.relu(self.gcn(x_gene))    # [batch_size, num_gene, hidden_dim]

        # 跨模态注意力计算（脑区→基因）
        Q_b = self.q_linear_mg(brain_gcn)
        K_g = self.k_linear_mg(gene_gcn)
        V_g = self.v_linear_mg(gene_gcn)

        attn_b2g = torch.matmul(Q_b, K_g.transpose(-1, -2)) / np.sqrt(self.hidden_dim)
        attn_b2g = attn_b2g.masked_fill(cross_adj == 0, -1e9)
        attn_b2g = F.softmax(attn_b2g, dim=-1)
        brain_out = torch.matmul(attn_b2g, V_g)

        # 跨模态注意力计算（基因→脑区）
        Q_g = self.q_linear_mg(gene_gcn)
        K_b = self.k_linear_mg(brain_gcn)
        V_b = self.v_linear_mg(brain_gcn)

        attn_g2b = torch.matmul(Q_g, K_b.transpose(-1, -2)) / np.sqrt(self.hidden_dim)
        attn_g2b = attn_g2b.masked_fill(cross_adj.transpose(-1, -2) == 0, -1e9)
        attn_g2b = F.softmax(attn_g2b, dim=-1)
        gene_out = torch.matmul(attn_g2b, V_b)

        return brain_out, gene_out


# 测试代码
if __name__ == "__main__":
    batch_size = 107
    num_brain = 116
    num_gene = 45
    feat_dim = 70
    hidden_dim = 70

    # 初始化模型
    mgtrans = MGTrans(feat_dim, hidden_dim)

    # 生成测试数据
    brain_input = torch.randn(batch_size, num_brain, feat_dim)
    gene_input = torch.randn(batch_size, num_gene, feat_dim)
    # 预先计算好的脑区-基因交叉关联矩阵
    cross_adj = torch.randn(batch_size, num_brain, num_gene)

    # 前向传播
    brain_mg_out, gene_mg_out = mgtrans(brain_input, gene_input, cross_adj)

    print(f"MGTrans脑区输出shape: {brain_mg_out.shape}")  # [107, 116, 70]
    print(f"MGTrans基因输出shape: {gene_mg_out.shape}")    # [107, 45, 70]