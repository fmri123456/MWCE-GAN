import torch
import torch.nn as nn
import numpy as np
import time
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import utils
import load_data
from generator import MWCEGenerator
from discriminator import MWCEDiscriminator

# 超参数设置
batch_size = 32
brain_nodes = 116
gene_nodes = 45
feat_dim = 70
hidden_dim = 70
num_evolve = 5
lr = 2e-4
epochs = 101

# 初始化生成器和判别器
generator = MWCEGenerator(feat_dim, hidden_dim, num_evolve)
discriminator = MWCEDiscriminator(brain_nodes, gene_nodes, feat_dim)

# 优化器
g_optimizer = optim.Adam(generator.parameters(), lr=lr)
d_optimizer = optim.Adam(discriminator.parameters(), lr=lr)

# 损失函数：二元交叉熵
criterion = nn.BCELoss()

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
real_brain_late = AD_F[:, :116, :]
real_gene_late = AD_F[:, 116:, :]

dataset = TensorDataset(init_brain, init_gene, brain_adj, gene_adj, cross_adj, real_brain_late, real_gene_late)
dataload = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

# 初始化指标
ACC, SEN, SPE, AUC, MCC, F1, TPR, FPR = 0, 0, 0, 0, 0, 0, 0, 0
max_acc = 0
D_loss = []
G_loss = []
acc_list = []
# 保存每个epoch的损失
epoch_losses = []

times = []

# 训练循环
print("开始训练...")
for epoch in range(epochs):
    start_time = time.time()
    for step, (init_brain, init_gene, brain_adj, gene_adj, cross_adj, real_brain_late, real_gene_late) in enumerate(dataload):
        print('第{}次训练第{}批数据'.format(epoch + 1, step + 1))
        # ---------------------
        #  训练判别器
        # ---------------------
        d_optimizer.zero_grad()

        # 生成器生成假样本
        fake_brain, fake_gene = generator(init_brain, init_gene, brain_adj, gene_adj, cross_adj)

        # 判别真实样本和假样本
        real_prob = discriminator(real_brain_late, real_gene_late)
        fake_prob = discriminator(fake_brain.detach(), fake_gene.detach())

        # 判别器损失：最大化 real_prob 最小化 fake_prob
        d_loss_real = criterion(real_prob, torch.ones_like(real_prob))
        d_loss_fake = criterion(fake_prob, torch.zeros_like(fake_prob))
        d_loss = (d_loss_real + d_loss_fake) / 2

        d_loss.backward()
        d_optimizer.step()

        # ---------------------
        #  训练生成器
        # ---------------------
        g_optimizer.zero_grad()

        # 重新生成假样本并计算损失
        fake_brain, fake_gene = generator(init_brain, init_gene, brain_adj, gene_adj, cross_adj)
        fake_prob = discriminator(fake_brain, fake_gene)

        # 生成器损失：让判别器认为假样本是真的
        g_loss = criterion(fake_prob, torch.ones_like(fake_prob))

        g_loss.backward()
        g_optimizer.step()

        # 保存每批数据的损失
        D_loss.append(d_loss)
        G_loss.append(g_loss)
    epoch_losses.append(sum(D_loss) / len(D_loss))
    # 打印训练日志
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
        # 测试集评估
        generator.eval()
        discriminator.eval()
        # 关闭梯度计算
        with torch.no_grad():
            # 定义标签
            num_test = test_F.shape[0]
            test_label = np.concatenate((np.zeros(int(num_test / 2)), np.ones(int(num_test / 2))))
            test_label = utils.onehot_encode(test_label)
            test_label = torch.LongTensor(np.where(test_label)[1])

            test_prob = discriminator(test_F[:, :116, :], test_F[:, 116:, :])
            acc = utils.accuracy(test_prob, test_label)
            print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            print("Test set results:",
                  "accuracy= {:.4f}".format(acc))
            print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            acc_list.append(float(acc))
        if max_acc < acc:
            max_acc = acc
            ACC, SPE, SEN, AUC, MCC, F1, TPR, FPR = utils.predict_indicators(test_prob, test_label)
    # 保持原有时间输出
    end_time = time.time()
    # 记录每次运行的时间
    times.append(end_time - start_time)
print("best accuracy={:.4f}".format(max_acc))
# 保存模型
torch.save(generator.state_dict(), "mwce_generator.pth")
torch.save(discriminator.state_dict(), "mwce_discriminator.pth")
np.save("ACC.npy", ACC)
np.save("SEN.npy", SEN)
np.save("SPE.npy", SPE)
np.save("AUC.npy", AUC)
np.save("MCC.npy", MCC)
np.save("TPR.npy", TPR)
np.save("FPR.npy", FPR)
loss_numpy = [loss.detach().cpu().item() for loss in epoch_losses]
np.save("loss.npy", loss_numpy)
print("模型保存完成！")

# 计算平均时间和标准差（误差）
mean_time = np.mean(times)
std_dev = np.std(times)
# 输出格式： 平均时间 +- 标准差
print(f"{mean_time:.2f} ± {std_dev:.2f}")