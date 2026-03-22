import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


class Generator(nn.Module):
    def __init__(self, x_dim, z_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + z_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, x_dim)
        self.relu = nn.ReLU()

    def forward(self, x, z):
        inputs = torch.cat([x, z], dim=1)
        hidden = self.relu(self.fc1(inputs))
        hidden = self.relu(self.fc2(hidden))
        return self.fc3(hidden)


class Discriminator(nn.Module):
    def __init__(self, x_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim * 2, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, x_dim)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, sample_a, sample_b):
        inputs = torch.cat([sample_a, sample_b], dim=1)
        hidden = self.relu(self.fc1(inputs))
        hidden = self.relu(self.fc2(hidden))
        return self.fc3(hidden)


class Mine(nn.Module):
    def __init__(self, x_dim):
        super().__init__()
        self.fc1 = nn.Linear(2 * x_dim, x_dim)
        self.fc2 = nn.Linear(2 * x_dim, x_dim)
        self.fc3 = nn.Linear(x_dim, x_dim)

    def forward(self, x, x_hat):
        inputs = torch.cat([x, x_hat], dim=1)
        hidden_1 = torch.tanh(self.fc1(inputs))
        hidden_2 = torch.tanh(self.fc2(inputs))
        mine_out = self.fc3(hidden_1 + hidden_2)
        return mine_out, torch.exp(mine_out)


def sample_z(num_rows, num_features):
    return np.random.normal(0.0, np.sqrt(1.0 / 3000.0), size=[num_rows, num_features])


def sample_indices(num_rows, batch_size):
    return np.random.permutation(num_rows)[:batch_size]


def permute_rows(x):
    return x[np.random.permutation(x.shape[0]), :]


def sample_swap_or_hint(num_rows, num_features, probability):
    return np.random.binomial(1, probability, size=[num_rows, num_features])


def compute_gradient_penalty(discriminator, x_real, x_fake, penalty_weight):
    batch_size = x_real.size(0)
    epsilon = torch.rand(batch_size, 1).expand_as(x_real)

    x_interpolated = epsilon * x_real + (1 - epsilon) * x_fake
    x_interpolated.requires_grad_(True)

    discriminator_output = discriminator(x_interpolated, torch.zeros_like(x_interpolated[:, 0:0]))
    gradients = autograd.grad(
        outputs=discriminator_output,
        inputs=x_interpolated,
        grad_outputs=torch.ones_like(discriminator_output),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradient_norm = gradients.view(batch_size, -1).norm(2, dim=1)
    return penalty_weight * ((gradient_norm - 1) ** 2).mean()


def train_knockoff_gan(x_train, lambda_weight=0.01, mu=1.0, batch_size=128, iterations=2000):
    num_rows = x_train.shape[0]
    x_dim = x_train.shape[1]
    z_dim = x_dim
    hidden_dim = x_dim
    gradient_penalty_weight = 10

    x_train = torch.tensor(x_train, dtype=torch.float32)

    generator = Generator(x_dim, z_dim, hidden_dim)
    discriminator = Discriminator(x_dim, hidden_dim)
    mine = Mine(x_dim)

    learning_rate = 1e-4
    optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate)
    optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate)
    optimizer_m = optim.Adam(mine.parameters(), lr=learning_rate)

    for _ in tqdm(range(iterations)):
        for _ in range(5):
            idx = sample_indices(num_rows, batch_size)
            x_batch_np = x_train[idx, :]
            x_batch = torch.tensor(x_batch_np, dtype=torch.float32)
            x_permuted = torch.tensor(permute_rows(x_batch_np), dtype=torch.float32)
            noise = torch.tensor(sample_z(batch_size, z_dim), dtype=torch.float32)
            swap_mask = torch.tensor(sample_swap_or_hint(batch_size, x_dim, 0.5), dtype=torch.float32)

            generated = generator(x_batch, noise)
            generated_detached = generated.detach()
            swapped_a = swap_mask * x_batch + (1 - swap_mask) * generated
            swapped_b = (1 - swap_mask) * x_batch + swap_mask * generated

            unswapped_score = discriminator(x_batch, generated)
            swapped_score = discriminator(swapped_a, swapped_b)

            x_unswapped = torch.concat([x_batch, generated], axis=1)
            x_swapped = torch.concat([swapped_a, swapped_b], axis=1)
            gradient_penalty = compute_gradient_penalty(
                discriminator, x_unswapped, x_swapped, gradient_penalty_weight
            )

            d_loss = swapped_score.mean() - unswapped_score.mean() + gradient_penalty
            optimizer_d.zero_grad()
            d_loss.backward()
            optimizer_d.step()

            mine_out, _ = mine(x_batch, generated_detached)
            _, exp_mine_out = mine(x_permuted, generated_detached)
            m_loss = -(mine_out.mean() - torch.log(exp_mine_out.mean()))

            optimizer_m.zero_grad()
            m_loss.backward()
            optimizer_m.step()

        idx = sample_indices(num_rows, batch_size)
        x_batch_np = x_train[idx, :]
        x_batch = torch.tensor(x_batch_np, dtype=torch.float32)
        x_permuted = torch.tensor(permute_rows(x_batch_np), dtype=torch.float32)
        noise = torch.tensor(sample_z(batch_size, z_dim), dtype=torch.float32)
        swap_mask = torch.tensor(sample_swap_or_hint(batch_size, x_dim, 0.5), dtype=torch.float32)

        generated = generator(x_batch, noise)
        fake_score = discriminator(generated, x_batch)
        swapped_a = swap_mask * x_batch + (1 - swap_mask) * generated
        swapped_b = (1 - swap_mask) * x_batch + swap_mask * generated
        swapped_score = discriminator(swapped_a, swapped_b)

        mine_out, _ = mine(x_batch, generated)
        _, exp_mine_out = mine(x_permuted, generated)
        m_loss = -(mine_out.mean() - torch.log(exp_mine_out.mean()))

        g_loss = -swapped_score.mean() + mu * (-fake_score.mean()) + lambda_weight * m_loss
        optimizer_g.zero_grad()
        g_loss.backward()
        optimizer_g.step()

    all_noise = torch.tensor(sample_z(num_rows, z_dim), dtype=torch.float32)
    all_x = torch.tensor(x_train, dtype=torch.float32)
    with torch.no_grad():
        x_knockoff = generator(all_x, all_noise)
    return x_knockoff.cpu().numpy()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate knockoff features with KnockoffGAN.")
    parser.add_argument("--input", required=True, help="Input CSV path.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--target", required=True, help="Target column name.")
    parser.add_argument("--iterations", default=2000, type=int, help="Number of GAN training iterations.")
    parser.add_argument("--batch-size", default=256, type=int, help="Training batch size.")
    parser.add_argument("--scale", default=1, type=int, choices=[0, 1], help="Whether to min-max scale features.")
    parser.add_argument("--seed", default=424, type=int, help="Random seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in {input_path}")

    features = [column for column in df.columns if column != args.target]
    x = df[features]
    if args.scale:
        scaler = MinMaxScaler(feature_range=(0, 1))
        x_values = scaler.fit_transform(x)
    else:
        x_values = x.values

    knockoffs = train_knockoff_gan(
        x_values,
        batch_size=args.batch_size,
        iterations=args.iterations,
    )

    knockoff_df = pd.DataFrame(knockoffs, columns=features)
    knockoff_df[args.target] = df[args.target]
    knockoff_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
