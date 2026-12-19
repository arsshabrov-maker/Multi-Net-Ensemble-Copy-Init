import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'=== NEURAL COPY-INITIALIZATION (ALL BRANCHES) vs STANDARD MLP | {device} ===')


def make_scan_data(n_train: int = 2400, n_test: int = 600, seed: int = 42):
    rng = np.random.RandomState(seed)

    def gen(is_test):
        if is_test:
            a, t, m, c = 2, rng.randint(3, 5), rng.randint(1, 3), rng.randint(0, 2)
        else:
            if rng.rand() < 0.75:
                a, t, m, c = rng.randint(0, 2), rng.randint(3, 5), rng.randint(0, 3), rng.randint(0, 2)
            else:
                a, t, m, c = 2, rng.randint(3, 5), 0, 0
        toks = [a, t, 5 + m if m > 0 else 0, 7 if c else 0]
        v = np.zeros(32, dtype=np.float32)
        for i, tk in enumerate(toks):
            v[i * 8 + tk] = 1.0
        return v, (a * 4 + (t - 3) * 2 + (m + c) % 2) % 12

    X_tr, y_tr = zip(*[gen(False) for _ in range(n_train)])
    X_te, y_te = zip(*[gen(True) for _ in range(n_test)])
    return (
        torch.tensor(np.array(X_tr), device=device),
        torch.tensor(np.array(y_tr), dtype=torch.long, device=device),
        torch.tensor(np.array(X_te), device=device),
        torch.tensor(np.array(y_te), dtype=torch.long, device=device),
        32,
        12,
    )


def make_spiral_data(n_train: int = 2400, n_test: int = 600, seed: int = 42):
    rng = np.random.RandomState(seed)
    proj = np.random.RandomState(99).randn(2, 16)
    n_classes = 6

    def gen(n):
        X, y = [], []
        for c in range(n_classes):
            r = np.linspace(0.2, 1.0, n // n_classes) + rng.normal(0, 0.04, n // n_classes)
            theta = np.linspace(c * 1.1, c * 1.1 + 4.2, n // n_classes) + rng.normal(0, 0.15, n // n_classes)
            pts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
            feat = np.sin(pts @ proj) + 0.5 * np.cos(2 * pts @ proj)
            X.append(feat.astype(np.float32))
            y.append(np.full(len(r), c, dtype=np.int64))
        return np.concatenate(X), np.concatenate(y)

    X_tr, y_tr = gen(n_train)
    X_te, y_te = gen(n_test)
    return (
        torch.tensor(X_tr, device=device),
        torch.tensor(y_tr, dtype=torch.long, device=device),
        torch.tensor(X_te, device=device),
        torch.tensor(y_te, dtype=torch.long, device=device),
        16,
        n_classes,
    )


def train_copy_layer(X_in: torch.Tensor, out_dim: int, steps: int = 180, seed: int = 42) -> nn.Linear:
    torch.manual_seed(seed)
    in_dim = X_in.size(1)
    enc = nn.Linear(in_dim, out_dim).to(device)
    dec = nn.Linear(out_dim, in_dim).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=0.005, weight_decay=1e-4)

    for _ in range(steps):
        opt.zero_grad()
        noisy_x = X_in + 0.08 * torch.randn_like(X_in)
        h = F.gelu(enc(noisy_x))
        x_hat = dec(h)
        loss = F.mse_loss(x_hat, X_in)
        loss.backward()
        opt.step()
    return enc


def build_5layer_net(in_dim: int, out_dim: int, hid: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hid), nn.GELU(),
        nn.Linear(hid, hid), nn.GELU(),
        nn.Linear(hid, hid), nn.GELU(),
        nn.Linear(hid, hid), nn.GELU(),
        nn.Linear(hid, out_dim),
    ).to(device)


def init_branch_1_cascade_copy(X_tr: torch.Tensor, in_dim: int, out_dim: int, hid: int = 64, freeze: bool = False, seed: int = 42):
    net = build_5layer_net(in_dim, out_dim, hid)
    curr_x = X_tr.detach()
    linear_indices = [0, 2, 4, 6]
    for idx_i, l_idx in enumerate(linear_indices):
        trained_enc = train_copy_layer(curr_x, hid, steps=150, seed=seed + idx_i)
        net[l_idx].load_state_dict(trained_enc.state_dict())
        if freeze:
            for p in net[l_idx].parameters():
                p.requires_grad = False
        with torch.no_grad():
            curr_x = F.gelu(net[l_idx](curr_x))
    return net


def init_branch_2_multi_net_ensemble_copy(X_tr: torch.Tensor, in_dim: int, out_dim: int, hid: int = 64, seed: int = 42):
    net = build_5layer_net(in_dim, out_dim, hid)
    part_w = hid // 4
    w_parts, b_parts = [], []
    for k in range(4):
        enc_k = train_copy_layer(X_tr, hid, steps=150, seed=seed + k * 100)
        with torch.no_grad():
            act = F.gelu(enc_k(X_tr))
            top_neurons = torch.topk(act.std(dim=0), k=part_w).indices
            w_parts.append(enc_k.weight.data[top_neurons])
            b_parts.append(enc_k.bias.data[top_neurons])
    with torch.no_grad():
        net[0].weight.data.copy_(torch.cat(w_parts, dim=0))
        net[0].bias.data.copy_(torch.cat(b_parts, dim=0))
    return net


def init_branch_3_deep_distill_to_1layer(X_tr: torch.Tensor, in_dim: int, out_dim: int, hid: int = 64, seed: int = 42):
    torch.manual_seed(seed)
    deep_teacher = nn.Sequential(
        nn.Linear(in_dim, hid), nn.GELU(),
        nn.Linear(hid, hid), nn.GELU(),
        nn.Linear(hid, hid), nn.GELU(),
    ).to(device)
    deep_dec = nn.Linear(hid, in_dim).to(device)
    opt_t = torch.optim.AdamW(list(deep_teacher.parameters()) + list(deep_dec.parameters()), lr=0.004)
    for _ in range(180):
        opt_t.zero_grad()
        F.mse_loss(deep_dec(deep_teacher(X_tr + 0.08 * torch.randn_like(X_tr))), X_tr).backward()
        opt_t.step()

    with torch.no_grad():
        target_deep_feat = deep_teacher(X_tr)

    net = build_5layer_net(in_dim, out_dim, hid)
    opt_s = torch.optim.AdamW(net[0].parameters(), lr=0.005)
    for _ in range(200):
        opt_s.zero_grad()
        F.mse_loss(F.gelu(net[0](X_tr)), target_deep_feat).backward()
        opt_s.step()
    return net


if __name__ == '__main__':
    DATASETS = [
        ('DATASET 1: FULL SCAN (Symbolic Logic)', make_scan_data, 35),
        ('DATASET 2: NESTED SPIRALS (Geometry)', make_spiral_data, 45),
    ]
    SEEDS = (42, 123, 2026)

    for ds_name, ds_fn, epochs in DATASETS:
        print('\n' + '=' * 98)
        print(ds_name)
        print('-' * 98)
        branches = [
            '0. Standard 5-Layer MLP (Random Init)',
            '1. Cascade Copy-Init (Unfrozen / Fine-Tune)',
            '2. Cascade Copy-Init (FROZEN Copy Layers)',
            '3. Multi-Net Ensemble Copy-Init (4 Copiers)',
            '4. Deep-to-1-Layer Distilled Copy-Init',
        ]
        scores = {b: [] for b in branches}

        for sd in SEEDS:
            X_tr, y_tr, X_te, y_te, in_d, out_d = ds_fn(seed=sd)

            for b_name in branches:
                torch.manual_seed(sd)
                if b_name.startswith('0.'):
                    model = build_5layer_net(in_d, out_d, hid=64)
                elif b_name.startswith('1.'):
                    model = init_branch_1_cascade_copy(X_tr, in_d, out_d, hid=64, freeze=False, seed=sd)
                elif b_name.startswith('2.'):
                    model = init_branch_1_cascade_copy(X_tr, in_d, out_d, hid=64, freeze=True, seed=sd)
                elif b_name.startswith('3.'):
                    model = init_branch_2_multi_net_ensemble_copy(X_tr, in_d, out_d, hid=64, seed=sd)
                else:
                    model = init_branch_3_deep_distill_to_1layer(X_tr, in_d, out_d, hid=64, seed=sd)

                trainable = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(trainable, lr=0.0025, weight_decay=1e-4)
                best_acc = 0.0
                for _ in range(epochs):
                    model.train()
                    perm = torch.randperm(len(X_tr), device=device)
                    for b in range(0, len(X_tr), 128):
                        idx = perm[b : b + 128]
                        opt.zero_grad()
                        F.cross_entropy(model(X_tr[idx]), y_tr[idx]).backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        best_acc = max(best_acc, (model(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                scores[b_name].append(best_acc)

        for b_name, vals in scores.items():
            print(f"{b_name:<45} | Test Acc: {np.mean(vals):5.2f}% ± {np.std(vals):4.2f}%")
    print('=' * 98)
