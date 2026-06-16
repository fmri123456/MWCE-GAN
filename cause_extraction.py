import torch
import numpy as np
import load_data
from generator import MWCEGenerator

def extract_key_factors(generator, init_brain, init_gene, brain_adj, gene_adj, cross_adj, top_k_brain=20, top_k_gene=10):
    """
    提取AD关键脑区和风险基因
    :param generator: 训练好的MWCEGenerator模型
    :param init_brain: 前驱阶段脑区特征 [batch_size, 116, 70]
    :param init_gene: 前驱阶段基因特征 [batch_size, 45, 70]
    :param brain_adj: 脑区关联矩阵 [batch_size, 116, 116]
    :param gene_adj: 基因关联矩阵 [batch_size, 45, 45]
    :param cross_adj: 脑区-基因交叉关联矩阵 [batch_size, 116, 45]
    :param top_k_brain: 筛选关键脑区的数量
    :param top_k_gene: 筛选风险基因的数量
    :return: 关键脑区索引、风险基因索引、脑区重要性分数、基因重要性分数
    """
    generator.eval()
    device = next(generator.parameters()).device
    init_brain = init_brain.to(device)
    init_gene = init_gene.to(device)
    brain_adj = brain_adj.to(device)
    gene_adj = gene_adj.to(device)
    cross_adj = cross_adj.to(device)

    # 记录每轮演化的特征
    brain_features = [init_brain]
    gene_features = [init_gene]
    current_brain = init_brain
    current_gene = init_gene

    with torch.no_grad():
        # 手动执行多轮演化，记录每一步特征
        for _ in range(generator.num_evolve):
            # 单组学演化
            brain_sg = generator.sgtrans_brain(current_brain, brain_adj)
            gene_sg = generator.sgtrans_gene(current_gene, gene_adj)
            # 多组学演化
            brain_mg, gene_mg = generator.mgtrans(current_brain, current_gene, cross_adj)
            # 特征融合
            current_brain = (brain_sg + brain_mg) / 2.0
            current_gene = (gene_sg + gene_mg) / 2.0
            # 保存当前特征
            brain_features.append(current_brain)
            gene_features.append(current_gene)

    # 计算特征变化量并累积
    brain_delta_sum = torch.zeros_like(init_brain)  # [batch_size, 116, 70]
    gene_delta_sum = torch.zeros_like(init_gene)    # [batch_size, 45, 70]

    for t in range(1, len(brain_features)):
        brain_delta = torch.abs(brain_features[t] - brain_features[t-1])
        gene_delta = torch.abs(gene_features[t] - gene_features[t-1])
        brain_delta_sum += brain_delta
        gene_delta_sum += gene_delta

    # 计算每个脑区/基因的重要性分数（按样本平均）
    brain_importance = torch.mean(brain_delta_sum, dim=(0, 2))  # [116]
    gene_importance = torch.mean(gene_delta_sum, dim=(0, 2))    # [45]

    # 筛选Top-K关键因素
    top_brain_indices = torch.topk(brain_importance, top_k_brain).indices.cpu().numpy()
    top_gene_indices = torch.topk(gene_importance, top_k_gene).indices.cpu().numpy()

    return top_brain_indices, top_gene_indices, brain_importance.cpu().numpy(), gene_importance.cpu().numpy()

# 测试代码
if __name__ == "__main__":
    # 超参数
    batch_size = 107
    brain_nodes = 116
    gene_nodes = 45
    feat_dim = 70
    hidden_dim = 70
    num_evolve = 5
    top_k_brain = 20
    top_k_gene = 10

    # 初始化生成器并加载权重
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

    # 提取关键病因
    top_brain, top_gene, brain_imp, gene_imp = extract_key_factors(
        generator, init_brain, init_gene, brain_adj, gene_adj, cross_adj, top_k_brain, top_k_gene
    )

    print(f"关键脑区索引(Top-{top_k_brain}): {top_brain}")
    print(f"风险基因索引(Top-{top_k_gene}): {top_gene}")
    print(f"脑区重要性分数前5: {brain_imp[top_brain[:5]]}")
    print(f"基因重要性分数前5: {gene_imp[top_gene[:5]]}")

    np.save("best_brain_idx.npy", top_brain)
    np.save("best_brain_imp.npy", brain_imp)
    np.save("best_gene_idx.npy", top_gene)
    np.save("best_gene_imp.npy", gene_imp)