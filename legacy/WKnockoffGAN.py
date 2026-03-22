# 安装依赖
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.autograd as autograd

# 网络模块
class Generator(nn.Module):
    def __init__(self, x_dim, z_dim, h_dim):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(x_dim + z_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, x_dim)
        self.relu = nn.ReLU()

    def forward(self, x, z):
        inputs = torch.cat([x, z], dim=1)
        hidden = self.relu(self.fc1(inputs))
        hidden = self.relu(self.fc2(hidden))
        output = self.fc3(hidden)
        return output

class Discriminator(nn.Module):
    def __init__(self, x_dim, h_dim):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(x_dim * 2, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, x_dim)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, sA, sB):
        input = torch.cat([sA, sB], 1)
        hidden = self.relu(self.fc1(input))
        hidden = self.relu(self.fc2(hidden))
        output = self.fc3(hidden)
        return output

class MINE(nn.Module):
    def __init__(self, x_dim):
        super(MINE, self).__init__()
        self.fc1 = nn.Linear(2 * x_dim, x_dim)
        self.fc2 = nn.Linear(2 * x_dim, x_dim)
        self.fc3 = nn.Linear(x_dim, x_dim)

    def forward(self, x, x_hat):
        # 拼接输入
        inp = torch.cat([x, x_hat], dim=1)
        h1 = torch.tanh(self.fc1(inp))
        h2 = torch.tanh(self.fc2(inp))
        # 将两部分相加后映射
        M_out = self.fc3(h1 + h2)
        Exp_M_out = torch.exp(M_out)
        return M_out, Exp_M_out

# 辅助函数
def sample_Z(m, n):
        return np.random.normal(0., np.sqrt(1./3000), size=[m, n])

def sample_X(n, batch_size):
    idx = np.random.permutation(n)[:batch_size]
    return idx

def Permute(x):
    idx = np.random.permutation(x.shape[0])
    return x[idx, :]

def sample_SH(m, n, p):
    # Bernoulli sampling for Swap (S) or Hint (H)
    return np.random.binomial(1, p, size=[m, n])

def compute_GP(D, X_real, X_fake, lamda):
    mb_size = X_real.size(0)
    eps = torch.rand(mb_size, 1).expand_as(X_real)

    X_inter = eps * X_real + (1 - eps) * X_fake
    X_inter.requires_grad_(True)

    D_inter = D(X_inter, torch.zeros_like(X_inter[:, 0:0]))

    grad_outputs1 = torch.ones_like(D_inter)
    grad = autograd.grad(outputs=D_inter,
                         inputs=X_inter,
                         grad_outputs=grad_outputs1,
                         create_graph=True,
                         retain_graph=True,
                         only_inputs=True)[0]
    grad_norm = grad.view(mb_size, -1).norm(2, dim=1)
    grad_pen = lamda * ((grad_norm - 1) ** 2).mean()

    return grad_pen

# WKnockoffGAN
def WKnockoffGAN(x_train, lamda = 0.01, mu = 1, mb_size=128, niter=2000):

    # 参数
    n = x_train.shape[0]
    x_dim = x_train.shape[1]
    z_dim = x_dim
    h_dim = x_dim
    lam = 10  # 梯度惩罚参数

    # 预处理
    x_train = torch.tensor(x_train, dtype=torch.float32)

    # 模型初始化
    G = Generator(x_dim, z_dim, h_dim)
    D = Discriminator(x_dim, h_dim)
    M = MINE(x_dim)

    # 优化器
    lr = 1e-4
    opt_D = optim.Adam(D.parameters(), lr=lr)
    opt_G = optim.Adam(G.parameters(), lr=lr)
    opt_M = optim.Adam(M.parameters(), lr=lr)

    # 训练循环
    d_loss_history = []
    g_loss_history = []

    for i in tqdm(range(niter)):
        for _ in range(5):
            # 采样minibatch
            idx = sample_X(n, mb_size)
            X_mb_np = x_train[idx, :]
            X_mb = torch.tensor(X_mb_np, dtype=torch.float32)
            # 生成X_hat
            X_hat_np = Permute(X_mb_np)
            X_hat = torch.tensor(X_hat_np, dtype=torch.float32)
            # 生成噪声
            Z_np = sample_Z(mb_size, z_dim)
            Z = torch.tensor(Z_np, dtype=torch.float32)
            # 生成 Swap
            S_np = sample_SH(mb_size, x_dim, 0.5)
            S = torch.tensor(S_np, dtype=torch.float32)

            # 1. Discriminator 训练
            # 生成样本
            G_sample = G(X_mb, Z)
            G_sample_detached = G_sample.detach()
            SwapA = S * X_mb + (1 - S) * G_sample
            SwapB = (1 - S) * X_mb + S * G_sample
            D_unswap = D(X_mb, G_sample)
            D_swap = D(SwapA, SwapB)

            # 计算梯度惩罚
            X_unswap = torch.concat([X_mb, G_sample], axis=1)
            X_swap = torch.concat([SwapA, SwapB], axis=1)
            grad_pen = compute_GP(D, X_unswap, X_swap, lam)

            # Discriminator 损失
            D_loss = D_swap.mean() - D_unswap.mean() + grad_pen
            d_loss_history.append(D_loss.item())

            opt_D.zero_grad()
            D_loss.backward()
            opt_D.step()

            # 2. MINE 训练
            # Without permutation
            M_out, _ = M(X_mb, G_sample_detached)
            # With permutation
            _, Exp_M_out = M(X_hat, G_sample_detached)

            M_loss = - (M_out.mean() - torch.log(Exp_M_out.mean()))

            opt_M.zero_grad()
            M_loss.backward()
            opt_M.step()

        # 3. Generator 训练
        batch_idx = sample_X(n, mb_size)
        X_mb_np = x_train[batch_idx, :]
        X_mb = torch.tensor(X_mb_np, dtype=torch.float32)
        X_hat_np = Permute(X_mb_np)
        X_hat = torch.tensor(X_hat_np, dtype=torch.float32)

        Z_np = sample_Z(mb_size, z_dim)
        Z = torch.tensor(Z_np, dtype=torch.float32)

        S_np = sample_SH(mb_size, x_dim, 0.5)
        S = torch.tensor(S_np, dtype=torch.float32)

        G_sample = G(X_mb, Z)
        D_fake = D(G_sample, X_mb)

        SwapA = S * X_mb + (1 - S) * G_sample
        SwapB = (1 - S) * X_mb + S * G_sample
        D_swap = D(SwapA, SwapB)

        # MINE 损失计算
        M_out, _ = M(X_mb, G_sample)
        _, Exp_M_out = M(X_hat, G_sample)
        M_loss = - (M_out.mean() - torch.log(Exp_M_out.mean()))

        # 生成器损失
        G_loss = - D_swap.mean() + mu * (- D_fake.mean()) + lamda * M_loss
        g_loss_history.append(G_loss.item())

        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

    # 损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(d_loss_history, label="d_loss", color='b')
    plt.plot(g_loss_history, label="g_loss", color='r')
    plt.legend()

    # 使用全部数据生成 knockoff
    n_all = x_train.shape[0]
    # 生成与 x_train 数量相同的 Z
    Z_all = sample_Z(n_all, z_dim)
    X_all = torch.tensor(x_train, dtype=torch.float32)
    Z_all_tensor = torch.tensor(Z_all, dtype=torch.float32)
    with torch.no_grad():
        X_knockoff = G(X_all, Z_all_tensor)

    return X_knockoff.cpu().numpy()

def init_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', help='输入文件路径')
    parser.add_argument('-o', help='输出文件路径')
    parser.add_argument('--bs', default=256, type=int, help='batch size')
    parser.add_argument('--it', default=1000, type=int, help='迭代次数')
    parser.add_argument('--target', help='目标变量名称')
    parser.add_argument('--xname', help='特征变量名称')
    parser.add_argument('--scale', default=1, type=int, help='是否归一化')
    return parser.parse_args()

if __name__ == "__main__":
    args = init_arg()
    df = pd.read_csv(args.i)
    niter = args.it
    use_scale = args.scale
    x_name = args.xname
    lbl = args.target
    features = list(df.columns)
    features.remove(lbl)

    # 数据归一化
    range_scaler = (0, 1)
    scaler = MinMaxScaler(feature_range=range_scaler)
    x = df[features]
    if use_scale:
        scaler.fit(x)
        x_scaled = scaler.transform(x)
    else:
        x_scaled = x.values

    # 生成 knockoff
    x_k = WKnockoffGAN(x_scaled, mb_size=args.bs, niter=niter)
    df_k = pd.DataFrame(x_k, columns=features)
    df_k[lbl] = df[lbl]
    df_k.to_csv(args.o, index=False)