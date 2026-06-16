import torch
import torch.nn as nn
import torch.nn.functional as F


class MWCEDiscriminator(nn.Module):
    def __init__(self, brain_nodes=116, gene_nodes=45, feat_dim=70, conv_kernel=3, hidden_dims=[512, 256]):
        super(MWCEDiscriminator, self).__init__()
        self.brain_nodes = brain_nodes
        self.gene_nodes = gene_nodes
        self.feat_dim = feat_dim

        # 卷积层：提取局部特征，核大小为conv_kernel，padding保证输出尺寸不变
        self.conv_brain = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2
        )
        self.conv_gene = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2
        )

        # 计算卷积后展平的维度
        conv_out_dim = 16 * feat_dim * (brain_nodes + gene_nodes)
        # 全连接层序列
        fc_layers = []
        prev_dim = conv_out_dim
        for dim in hidden_dims:
            fc_layers.append(nn.Linear(prev_dim, dim))
            fc_layers.append(nn.ReLU())
            prev_dim = dim
        # 输出层：Sigmoid激活输出0-1概率
        fc_layers.append(nn.Linear(prev_dim, 1))
        fc_layers.append(nn.Sigmoid())
        self.fc_net = nn.Sequential(*fc_layers)

    def forward(self, brain_feat, gene_feat):
        """
        :param brain_feat: 脑区特征矩阵 [batch_size, brain_nodes, feat_dim]
        :param gene_feat: 基因特征矩阵 [batch_size, gene_nodes, feat_dim]
        :return: 判别概率 [batch_size, 1]，1为真实，0为生成
        """
        batch_size = brain_feat.shape[0]

        # 增加卷积需要的通道维度 [batch_size, 1, nodes, feat_dim]
        brain_feat = brain_feat.unsqueeze(1)
        gene_feat = gene_feat.unsqueeze(1)

        # 卷积层提取局部特征
        brain_conv = F.relu(self.conv_brain(brain_feat))
        gene_conv = F.relu(self.conv_gene(gene_feat))

        # 展平并拼接脑区和基因特征
        brain_flat = brain_conv.view(batch_size, -1)
        gene_flat = gene_conv.view(batch_size, -1)
        concat_feat = torch.cat([brain_flat, gene_flat], dim=1)

        # 全连接层判别
        prob = self.fc_net(concat_feat)
        return prob


# 测试代码
if __name__ == "__main__":
    # 输入维度匹配需求：[107, 116, 70] 脑区，[107, 45, 70] 基因
    batch_size = 107
    brain_nodes = 116
    gene_nodes = 45
    feat_dim = 70

    # 初始化判别器
    discriminator = MWCEDiscriminator(
        brain_nodes=brain_nodes,
        gene_nodes=gene_nodes,
        feat_dim=feat_dim
    )

    # 生成测试数据：真实数据和生成数据
    real_brain = torch.randn(batch_size, brain_nodes, feat_dim)
    real_gene = torch.randn(batch_size, gene_nodes, feat_dim)
    fake_brain = torch.randn(batch_size, brain_nodes, feat_dim)
    fake_gene = torch.randn(batch_size, gene_nodes, feat_dim)

    # 前向传播
    real_prob = discriminator(real_brain, real_gene)
    fake_prob = discriminator(fake_brain, fake_gene)

    print(f"真实数据判别概率shape: {real_prob.shape}")  # 预期 [107, 1]
    print(f"生成数据判别概率shape: {fake_prob.shape}")  # 预期 [107, 1]
    print(f"真实数据概率均值: {real_prob.mean().item():.4f}")
    print(f"生成数据概率均值: {fake_prob.mean().item():.4f}")