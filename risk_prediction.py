import torch
import numpy as np
import load_data
from generator import MWCEGenerator

def cosine_similarity(x, y):
    """
    计算两个特征矩阵的余弦相似度
    :param x: 生成的特征矩阵 [batch_size, num_nodes, feat_dim]
    :param y: 真实AD特征矩阵 [batch_size, num_nodes, feat_dim]
    :return: 相似度值 [batch_size]
    """
    batch_size = x.shape[0]
    x_flat = x.reshape(batch_size, -1)
    y_flat = y.reshape(batch_size, -1)
    dot_product = torch.sum(x_flat * y_flat, dim=1)
    x_norm = torch.norm(x_flat, dim=1)
    y_norm = torch.norm(y_flat, dim=1)
    similarity = dot_product / (x_norm * y_norm + 1e-8)
    return similarity

def ad_risk_prediction(generator, init_brain, init_gene, brain_adj, gene_adj, cross_adj, real_ad_brain, real_ad_gene):
    """
    阿尔兹海默症风险预测
    :param generator: 训练好的MWCEGenerator模型
    :param init_brain: 前驱阶段脑区特征 [batch_size, 116, 70]
    :param init_gene: 前驱阶段基因特征 [batch_size, 45, 70]
    :param brain_adj: 脑区关联矩阵 [batch_size, 116, 116]
    :param gene_adj: 基因关联矩阵 [batch_size, 45, 45]
    :param cross_adj: 脑区-基因交叉关联矩阵 [batch_size, 116, 45]
    :param real_ad_brain: 真实AD脑区特征 [batch_size, 116, 70]
    :param real_ad_gene: 真实AD基因特征 [batch_size, 45, 70]
    :return: 每个样本的AD风险概率 [batch_size]
    """
    generator.eval()
    with torch.no_grad():
        # 生成演化后的特征
        fake_brain, fake_gene = generator(init_brain, init_gene, brain_adj, gene_adj, cross_adj)
        # 计算相似度
        rho_b = cosine_similarity(fake_brain, real_ad_brain)
        rho_g = cosine_similarity(fake_gene, real_ad_gene)
        # 计算风险概率
        prob_b = 1 / (1 + torch.exp(-rho_b))
        prob_g = 1 / (1 + torch.exp(-rho_g))
        risk_prob = (prob_b + prob_g) / 2
    return risk_prob

# 测试代码
if __name__ == "__main__":
    # 超参数
    batch_size = 107
    brain_nodes = 116
    gene_nodes = 45
    feat_dim = 70
    hidden_dim = 70
    num_evolve = 5

    # 初始化生成器并加载训练好的权重
    generator = MWCEGenerator(feat_dim, hidden_dim, num_evolve)
    generator.load_state_dict(torch.load("mwce_generator.pth"))

    # 加载数据，包括AD、LMCI
    LMCI_F, LMCI_W, LMCI_A, AD_F, AD_W, AD_A, test_F, test_W, test_A = load_data.load()

    # 初始特征
    init_brain = LMCI_F[:, :116, :]
    init_gene = LMCI_F[:, 116:, :]
    # 关联矩阵
    brain_adj = LMCI_W[:, :116, :116]
    gene_adj = LMCI_W[:, 116:, 116:]
    cross_adj = LMCI_W[:, :116, 116:]
    # 真实后期数据（标签）
    real_ad_brain = AD_F[:, :116, :]
    real_ad_gene = AD_F[:, 116:, :]

    # 风险预测
    risk_probs = ad_risk_prediction(
        generator, init_brain, init_gene, brain_adj, gene_adj, cross_adj, real_ad_brain, real_ad_gene
    )

    print(f"风险概率shape: {risk_probs.shape}")  # [32]
    print(f"风险概率示例: {risk_probs[:5].numpy()}")