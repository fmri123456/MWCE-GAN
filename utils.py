import numpy as np
import torch
import math
from sklearn.metrics import roc_auc_score
from collections import deque, defaultdict
import itertools

def accuracy(output, label):
    # 计算 output 每一行的最大值，并返回最大值的索引。
    preds = torch.argmax(output, dim=1)
    correct = (preds == label).sum().item()
    return correct / label.size(0)

def onehot_encode(labes):
    classes = set(labes)
    classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
    labes_onehot = np.array(list(map(classes_dict.get, labes)), dtype=np.int32)
    #print(labes_onehot.shape)
    return labes_onehot

def predict_indicators(output, label):
    output = output.max(1)[1].type_as(label)
    TP = ((output == 1) & (label == 1)).sum()
    TN = ((output == 0) & (label == 0)).sum()
    FP = ((output == 0) & (label == 1)).sum()
    FN = ((output == 1) & (label == 0)).sum()
    ACC = (TP + TN) / (TP + TN + FP + FN)
    SEN = TP / (TP + FN)
    SPE = TN / (FP + TN)
    TPR = TP / (TP + FN)
    FPR = FP / (TP + FP)
    output = output.detach().numpy()
    label = label.detach().numpy()
    output[np.isnan(output)] = 0
    AUC = roc_auc_score(label, output)
    MCC = (TP * TN - FP * FN) / math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    F1 = TP / (TP + 0.5 * FP + 0.5 * FN)
    return ACC, SPE, SEN, AUC, MCC, F1, TPR, FPR

# 权重矩阵(皮尔逊相关系数)
def set_weight(X):
    X = X.detach().numpy()
    # 节点个数
    row = X.shape[0]
    # 特征个数
    col = X.shape[1]
    # 初始化权重矩阵
    W = np.zeros((row, col, col))
    for k in range(row):
        for i in range(col):
            for j in range(col):
                # 主对角线元素为0
                if j != i:
                    # Pearson
                    W[k][i][j] = np.min(np.corrcoef(X[k][i], X[k][j]))
                    # Spearman
                    # W[k][i][j] = stats.spearmanr(X[k][i], X[k][j])[0]  # 返回两个值：correlation,pvalue。
                    # Kendall
                    # W[k][i][j] = stats.kendalltau(X[k][i], X[k][j])[0]  # 返回两个值：correlation,pvalue。
    W = weight_threshold(W)
    W = torch.FloatTensor(W)
    return W

# 权重矩阵阈值化(关联系数最小的20%元素置0)
def weight_threshold(W):
    row = W.shape[0]
    col = W.shape[1]
    result = np.zeros((row, col, col))
    for i in range(row):
        threshold = np.sort(np.abs(W[i].flatten()))[int(col * col * 0.2)]  # 阈值
        result[i] = W[i] * (np.abs(W[i]) >= threshold)
    return result

# 邻接矩阵
def set_A(W):
    W = W.detach().numpy()
    row = W.shape[0]
    col = W.shape[1]
    A = np.zeros((row, col, col))
    for k in range(row):
        for i in range(col):
            for j in range(col):
                if W[k, i, j] != 0:
                    A[k, i, j] = 1
    A = torch.FloatTensor(A)
    return A
