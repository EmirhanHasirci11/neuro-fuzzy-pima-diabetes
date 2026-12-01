"""ANFIS and MLP classifiers in PyTorch, with a shared training loop.

ANFIS (Jang, 1993), first-order Takagi-Sugeno, five layers:
  L1  Gaussian membership  mu_rj(x_j) = exp(-(x_j - c_rj)^2 / (2 s_rj^2))
  L2  rule firing          w_r = prod_j mu_rj(x_j)              (product t-norm)
  L3  normalisation        wbar_r = w_r / sum_k w_k
  L4  consequent           f_r = p_r . x + q_r                  (linear in the inputs)
  L5  output               z = sum_r wbar_r f_r ; P(y=1) = sigmoid(z)
Rules use a scatter partition: each rule has its own Gaussian per input, initialised
by k-means (a grid of 2 sets on 8 inputs would already need 2^8 = 256 rules).
All parameters are trained end to end by gradient descent on binary cross-entropy
(the classic hybrid LSE + backprop rule targets a squared-error regression output).

MLP: one hidden ReLU layer, sigmoid output, same loss and training loop.
Both use early stopping on a validation split taken from the training data only.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

torch.set_num_threads(4)


class ANFISNet(nn.Module):
    def __init__(self, X, n_rules, seed):
        super().__init__()
        km = KMeans(n_clusters=n_rules, n_init=10, random_state=seed).fit(X)
        centers = km.cluster_centers_
        sig = np.ones_like(centers)
        for r in range(n_rules):
            pts = X[km.labels_ == r]
            if len(pts) > 1:
                sig[r] = pts.std(axis=0)
        sig = np.clip(sig, 0.3, 3.0)
        d = X.shape[1]
        self.c = nn.Parameter(torch.tensor(centers, dtype=torch.float32))
        self.log_s = nn.Parameter(torch.tensor(np.log(sig), dtype=torch.float32))
        self.p = nn.Parameter(torch.zeros(n_rules, d))
        self.q = nn.Parameter(torch.zeros(n_rules))

    def firing(self, x):                                   # normalised firing strengths (N, R)
        s = torch.exp(self.log_s)
        log_w = -0.5 * (((x[:, None, :] - self.c[None]) / s[None]) ** 2).sum(-1)   # log of product of Gaussians
        return torch.softmax(log_w, dim=1)                 # = w_r / sum_k w_k, computed stably

    def forward(self, x):
        wbar = self.firing(x)
        f = x @ self.p.T + self.q                          # (N, R) rule outputs
        return (wbar * f).sum(1)                           # logit


class MLPNet(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class TorchClassifier:
    """kind = "anfis" (param n_rules) or "mlp" (param hidden)."""

    def __init__(self, kind, n_rules=4, hidden=16, weight_decay=1e-4, pos_weight=1.0,
                 lr=0.01, max_epochs=600, patience=60, val_size=0.15, seed=0):
        self.kind, self.n_rules, self.hidden = kind, n_rules, hidden
        self.weight_decay, self.pos_weight, self.lr = weight_decay, pos_weight, lr
        self.max_epochs, self.patience, self.val_size, self.seed = max_epochs, patience, val_size, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=self.val_size, stratify=y,
                                              random_state=self.seed)
        if self.kind == "anfis":
            self.net = ANFISNet(Xtr, self.n_rules, self.seed)
        else:
            self.net = MLPNet(X.shape[1], self.hidden)
        pw = (len(ytr) - ytr.sum()) / ytr.sum() if self.pos_weight == "balanced" else float(self.pos_weight)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))
        plain = nn.BCEWithLogitsLoss()                     # unweighted loss for the curves
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
        Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
        best, best_state, wait = np.inf, None, 0
        self.curve_ = []
        for ep in range(self.max_epochs):
            self.net.train(); opt.zero_grad()
            out = self.net(Xt); loss = loss_fn(out, yt); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                tr_out, va_out = self.net(Xt), self.net(Xv)
                tr_l, va_l = plain(tr_out, yt).item(), plain(va_out, yv).item()
                va_sel = loss_fn(va_out, yv).item()        # early stopping on the training objective
                tr_acc = ((tr_out > 0).float() == yt).float().mean().item()
                va_acc = ((va_out > 0).float() == yv).float().mean().item()
            self.curve_.append(dict(epoch=ep + 1, train_loss=tr_l, val_loss=va_l,
                                    train_acc=tr_acc, val_acc=va_acc))
            if va_sel < best - 1e-5:
                best, best_state, wait, self.best_epoch_ = va_sel, copy.deepcopy(self.net.state_dict()), 0, ep + 1
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict_proba1(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(X, dtype=torch.float32))).numpy()

    def predict(self, X):
        return (self.predict_proba1(X) >= 0.5).astype(int)

    @property
    def n_rules_(self):
        return self.n_rules if self.kind == "anfis" else None
