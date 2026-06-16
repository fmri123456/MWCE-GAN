import torch
import torch.nn as nn
from sgtrans import SGTrans
from mgtrans import MGTrans


class MWCEGenerator(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_evolve=5, theta=0.1, rho=0.1):
        super(MWCEGenerator, self).__init__()
        self.num_evolve = num_evolve
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim

        # 初始化单组学和多组学模块
        self.sgtrans_brain = SGTrans(feat_dim, hidden_dim, theta)
        self.sgtrans_gene = SGTrans(feat_dim, hidden_dim, theta)
        self.mgtrans = MGTrans(feat_dim, hidden_dim, rho)

    def forward(self, brain_init, gene_init, brain_adj, gene_adj, cross_adj):
        """
        :param brain_init: 初始脑区特征 [batch_size, 116, 70]
        :param gene_init: 初始基因特征 [batch_size, 45, 70]
        :param brain_adj: 脑区关联矩阵 [batch_size, 116, 116]
        :param gene_adj: 基因关联矩阵 [batch_size, 45, 45]
        :param cross_adj: 脑区-基因交叉关联矩阵 [batch_size, 116, 45]
        :return: 多轮演化后的脑区、基因特征矩阵
        """
        brain_h = brain_init
        gene_h = gene_init

        for _ in range(self.num_evolve):
            # 单组学演化
            brain_sg = self.sgtrans_brain(brain_h, brain_adj)
            gene_sg = self.sgtrans_gene(gene_h, gene_adj)

            # 多组学演化
            brain_mg, gene_mg = self.mgtrans(brain_h, gene_h, cross_adj)

            # 特征融合
            brain_h = (brain_sg + brain_mg) / 2.0
            gene_h = (gene_sg + gene_mg) / 2.0

        return brain_h, gene_h


# 测试代码
if __name__ == "__main__":
    batch_size = 107
    num_brain = 116
    num_gene = 45
    feat_dim = 70
    hidden_dim = 70
    num_evolve = 5

    # 初始化生成器
    generator = MWCEGenerator(feat_dim, hidden_dim, num_evolve)

    # 生成初始特征和关联矩阵
    brain_init = torch.randn(batch_size, num_brain, feat_dim)
    gene_init = torch.randn(batch_size, num_gene, feat_dim)
    brain_adj = torch.randn(batch_size, num_brain, num_brain)
    gene_adj = torch.randn(batch_size, num_gene, num_gene)
    cross_adj = torch.randn(batch_size, num_brain, num_gene)

    # 前向传播
    brain_final, gene_final = generator(brain_init, gene_init, brain_adj, gene_adj, cross_adj)

    print(f"生成器最终脑区特征shape: {brain_final.shape}")  # [107, 116, 70]
    print(f"生成器最终基因特征shape: {gene_final.shape}")    # [107, 45, 70]