"""
NEFCLASS: a from-scratch NumPy implementation of the neuro-fuzzy classifier
of Nauck & Kruse (1995, 1997), with the NEFCLASS-J pruning ideas
(Nauck & Kruse 1999; Nauck 2003).

Architecture (3-layer fuzzy perceptron)
---------------------------------------
U1  input units        one per feature x_i
U2  rule units         activation tau_R(x) = min_i mu_{i,j(R,i)}(x_i)        (t-norm = min)
U3  class units        o_c(x) = max_{R: con(R)=c} tau_R(x)                    (t-conorm = max)
                       prediction = argmax_c o_c(x)                           (winner takes all)

* Connections U1 -> U2 carry fuzzy sets (linguistic terms). They are SHARED:
  every rule that uses "x_i is large" points to the same fuzzy set, so a term
  has exactly one meaning in the whole rule base.
* Connections U2 -> U3 are fixed to 1 (no rule weights), which keeps the
  rule base readable as plain IF-THEN rules.
* A missing input value gets membership 1 for every term (NEFCLASS-J).

Learning
--------
1. Structure learning (modified Wang-Mendel): every training pattern proposes
   the antecedent made of its best-matching terms; the consequent of a
   candidate is the class with the largest summed activation; candidates are
   ranked by the performance measure
        P_R = (1/N) * sum_p tau_R(p) * (+1 if class(p) = con(R) else -1)
   and the best k rules ("best") or best k/m per class ("best per class")
   are kept.
2. Fuzzy set learning (heuristic, backprop-like, NOT gradient descent):
        delta_c = t_c - o_c                                 output error
        delta_R = (tau_R (1 - tau_R) + eps) * delta_con(R)  rule error
   Only the term that produced the minimum in rule R is changed:
        db = sigma * delta_R * (c - a) * sgn(x - b)
        da = -sigma * delta_R * (c - a) + db
        dc =  sigma * delta_R * (c - a) + db
   followed by constraints (order kept, sets always overlap, stay in domain).
3. Pruning (NEFCLASS-J style, greedy, a change is kept only if the number of
   training errors does not increase): by correlation (variables), by
   classification frequency (rules), by redundancy (terms), by fuzziness
   (terms); fuzzy sets are retrained afterwards.
"""
from __future__ import annotations

import numpy as np

TERM_NAMES = {
    1: ["any"],
    2: ["small", "large"],
    3: ["small", "medium", "large"],
    4: ["small", "medium-small", "medium-large", "large"],
    5: ["very small", "small", "medium", "large", "very large"],
}


class NEFCLASS:
    def __init__(self, n_sets=2, max_rules=4, rule_selection="best_per_class",
                 learning_rate=0.5, epochs=150, eps=0.05, prune=True,
                 retrain_epochs=50, partition="range", class_weight=None,
                 random_state=0):
        self.partition = partition          # "range": even over [min,max]; "quantile": centres at data quantiles
        self.class_weight = class_weight    # None or "balanced" (weights errors and rule scores by 1/class frequency)
        self.n_sets = n_sets
        self.max_rules = max_rules
        self.rule_selection = rule_selection
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.eps = eps
        self.prune = prune
        self.retrain_epochs = retrain_epochs
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # fuzzy partitions
    # ------------------------------------------------------------------ #
    def _init_partitions(self, X):
        n_feat = X.shape[1]
        q = self.n_sets
        self.lo_ = np.nanmin(X, axis=0)
        self.hi_ = np.nanmax(X, axis=0)
        A = np.zeros((n_feat, q)); B = np.zeros((n_feat, q)); C = np.zeros((n_feat, q))
        for i in range(n_feat):
            if self.partition == "quantile" and q > 1:
                # centres at evenly spaced quantiles (robust to skewed features)
                centers = np.nanquantile(X[:, i], np.linspace(0.05, 0.95, q))
                centers = np.maximum.accumulate(centers + np.arange(q) * 1e-9)
            else:
                centers = np.linspace(self.lo_[i], self.hi_[i], q)
            gaps = np.diff(centers) if q > 1 else np.array([self.hi_[i] - self.lo_[i]])
            B[i] = centers
            A[i] = centers - np.r_[gaps[0], gaps]      # left foot at previous centre
            C[i] = centers + np.r_[gaps, gaps[-1]]     # right foot at next centre
        self.A_, self.B_, self.C_ = A, B, C

    def memberships(self, X, A=None, B=None, C=None):
        """Return mu with shape (N, n_features, n_sets). Leftmost and rightmost
        terms are shoulders (trapezoids open to the domain border)."""
        A = self.A_ if A is None else A
        B = self.B_ if B is None else B
        C = self.C_ if C is None else C
        q = A.shape[1]
        x = X[:, :, None]
        a, b, c = A[None], B[None], C[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            left = np.where(b > a, (x - a) / (b - a), 1.0)
            right = np.where(c > b, (c - x) / (c - b), 1.0)
        mu = np.where(x <= b, left, right)
        mu = np.clip(mu, 0.0, 1.0)
        if q > 1:
            mu[:, :, 0] = np.where(X <= B[None, :, 0], 1.0, mu[:, :, 0])
            mu[:, :, -1] = np.where(X >= B[None, :, -1], 1.0, mu[:, :, -1])
        else:
            mu[:] = 1.0
        mu = np.where(np.isnan(x), 1.0, mu)          # missing value -> 1
        return mu

    # ------------------------------------------------------------------ #
    # forward pass
    # ------------------------------------------------------------------ #
    def _rule_activations(self, mu, ant=None):
        """tau (N,R) and the index of the feature giving the minimum (N,R)."""
        ant = self.ant_ if ant is None else ant
        N, n_feat, _ = mu.shape
        R = ant.shape[0]
        if R == 0:
            return np.zeros((N, 0)), np.zeros((N, 0), dtype=int)
        idx = np.where(ant < 0, 0, ant)                       # (R, F)
        g = mu[:, np.arange(n_feat)[None, :], idx]            # (N, R, F)
        g = np.where((ant < 0)[None], 1.0, g)                 # don't care -> 1
        arg = np.argmin(g, axis=2)
        tau = np.take_along_axis(g, arg[:, :, None], axis=2)[:, :, 0]
        return tau, arg

    def _class_outputs(self, tau, con=None):
        con = self.con_ if con is None else con
        N = tau.shape[0]
        o = np.zeros((N, self.n_classes_))
        for k in range(self.n_classes_):
            m = con == k
            if m.any():
                o[:, k] = tau[:, m].max(axis=1)
        return o

    def decision_function(self, X):
        mu = self.memberships(np.asarray(X, float))
        tau, _ = self._rule_activations(mu)
        return self._class_outputs(tau)

    def predict(self, X):
        """Class index, or -1 if no rule fires (pattern is 'not classified')."""
        o = self.decision_function(X)
        pred = o.argmax(axis=1)
        pred[o.max(axis=1) <= 0] = -1
        out = np.full(pred.shape, -1, dtype=int)
        ok = pred >= 0
        out[ok] = self.classes_[pred[ok]]
        return out

    def _n_errors(self, X, y_idx, ant=None, con=None, params=None):
        mu = self.memberships(X, *(params or (None, None, None)))
        tau, _ = self._rule_activations(mu, ant)
        o = self._class_outputs(tau, con)
        pred = o.argmax(axis=1)
        pred[o.max(axis=1) <= 0] = -1
        return float((self.w_[y_idx] * (pred != y_idx)).sum())

    # ------------------------------------------------------------------ #
    # 1) structure learning
    # ------------------------------------------------------------------ #
    def _learn_rules(self, X, y_idx):
        mu = self.memberships(X)
        prop = mu.argmax(axis=2)                               # best-matching term per variable
        prop[np.isnan(X)] = -1                                 # missing value -> no condition on it
        cand = np.unique(prop, axis=0)                         # antecedents proposed by the data
        tau, _ = self._rule_activations(mu, cand)              # (N, Rc)
        Y = np.eye(self.n_classes_)[y_idx] * self.w_[y_idx][:, None]   # class-weighted targets
        class_act = tau.T @ Y                                  # (Rc, C) summed activation per class
        con = class_act.argmax(axis=1)
        sign = np.where(Y[:, con] > 0, 1.0, -1.0) * self.w_[y_idx][:, None]
        perf = (tau * sign).mean(axis=0)
        self.candidates_ = len(cand)

        k = self.max_rules
        if self.rule_selection == "best":
            order = np.argsort(-perf)[:k]
        elif self.rule_selection == "best_per_class":
            per = max(1, k // self.n_classes_)
            order = []
            for c in range(self.n_classes_):
                ids = np.where(con == c)[0]
                ids = ids[np.argsort(-perf[ids])][:per]
                order.extend(ids.tolist())
            order = np.array(order, dtype=int)
        else:
            raise ValueError(self.rule_selection)
        self.ant_ = cand[order].astype(int)
        self.con_ = con[order].astype(int)
        self.perf_ = perf[order]

    # ------------------------------------------------------------------ #
    # 2) fuzzy set learning
    # ------------------------------------------------------------------ #
    def _constrain(self):
        A, B, C = self.A_, self.B_, self.C_
        q = B.shape[1]
        w = 1e-3 * (self.hi_ - self.lo_ + 1e-12)[:, None]
        B[:] = np.clip(B, self.lo_[:, None], self.hi_[:, None])
        for j in range(1, q):                                   # keep relative order of centres
            B[:, j] = np.maximum(B[:, j], B[:, j - 1] + w[:, 0])
        rng = (self.hi_ - self.lo_)[:, None]
        A[:] = np.clip(np.minimum(A, B - w), self.lo_[:, None] - rng, None)   # a < b, bounded support
        C[:] = np.clip(np.maximum(C, B + w), None, self.hi_[:, None] + rng)   # c > b, bounded support
        if q > 1:                                               # always overlap: a_{j+1} < c_j
            gap = A[:, 1:] >= C[:, :-1]
            mid = 0.5 * (B[:, 1:] + B[:, :-1])
            A[:, 1:] = np.where(gap, mid - w, A[:, 1:])
            C[:, :-1] = np.where(gap, mid + w, C[:, :-1])

    def _train_fuzzy_sets(self, X, y_idx, epochs):
        N, F = X.shape
        Y = np.eye(self.n_classes_)[y_idx]
        best = (self._n_errors(X, y_idx), self.A_.copy(), self.B_.copy(), self.C_.copy())
        hist = [best[0]]
        sigma = self.learning_rate
        self._record(X, y_idx)
        for ep in range(epochs):
            mu = self.memberships(X)
            tau, arg = self._rule_activations(mu)
            o = self._class_outputs(tau)
            d_out = (Y - o) * self.w_[y_idx][:, None]               # (N, C), class-weighted
            d_rule = (tau * (1 - tau) + self.eps) * d_out[:, self.con_]
            d_rule = np.where(tau > 0, d_rule, 0.0)                 # only rules that fired
            R = self.ant_.shape[0]
            r_idx = np.broadcast_to(np.arange(R)[None], tau.shape)
            feat = arg                                              # feature giving the min
            term = self.ant_[r_idx, feat]
            valid = (term >= 0) & (tau > 0)
            xv = X[np.arange(N)[:, None], feat]
            valid &= ~np.isnan(xv)
            f, t, x, d = feat[valid], term[valid], xv[valid], d_rule[valid]
            a, b, c = self.A_[f, t], self.B_[f, t], self.C_[f, t]
            db = sigma * d * (c - a) * np.sign(x - b)
            da = -sigma * d * (c - a) + db
            dc = sigma * d * (c - a) + db
            dA = np.zeros_like(self.A_); dB = np.zeros_like(self.B_); dC = np.zeros_like(self.C_)
            np.add.at(dA, (f, t), da); np.add.at(dB, (f, t), db); np.add.at(dC, (f, t), dc)
            self.A_ += dA / N; self.B_ += dB / N; self.C_ += dC / N
            self._constrain()
            err = self._n_errors(X, y_idx)
            hist.append(err)
            self._record(X, y_idx)
            if err < best[0]:
                best = (err, self.A_.copy(), self.B_.copy(), self.C_.copy())
        _, self.A_, self.B_, self.C_ = best                         # keep the best fuzzy sets
        return hist

    # ------------------------------------------------------------------ #
    # 3) pruning (NEFCLASS-J strategies, greedy)
    # ------------------------------------------------------------------ #
    def _try(self, X, y_idx, ant, con, cur):
        if ant.shape[0] == 0 or len(np.unique(con)) < self.n_classes_:
            return False, cur
        e = self._n_errors(X, y_idx, ant, con)
        return (e <= cur), (e if e <= cur else cur)

    def _dedupe(self):
        keys, keep = set(), []
        for r in range(self.ant_.shape[0]):
            k = (tuple(self.ant_[r]), self.con_[r])
            if k not in keys:
                keys.add(k); keep.append(r)
        self.ant_, self.con_ = self.ant_[keep], self.con_[keep]

    def _prune(self, X, y_idx):
        log = []
        cur = self._n_errors(X, y_idx)
        # (a) by correlation: drop variables with the weakest correlation to the class
        Xf = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        corr = np.array([abs(np.corrcoef(Xf[:, i], y_idx)[0, 1]) if Xf[:, i].std() > 0 else 0
                         for i in range(X.shape[1])])
        for i in np.argsort(corr):
            if (self.ant_[:, i] < 0).all():
                continue
            ant = self.ant_.copy(); ant[:, i] = -1
            ok, cur2 = self._try(X, y_idx, ant, self.con_, cur)
            if ok:
                self.ant_, cur = ant, cur2; log.append(f"variable {i} removed")
        self._dedupe()
        # (b) by classification frequency: drop rules that rarely win
        mu = self.memberships(X); tau, _ = self._rule_activations(mu)
        wins = np.zeros(self.ant_.shape[0])
        if tau.size:
            winner = tau.argmax(axis=1)
            for r in winner[tau.max(axis=1) > 0]:
                wins[r] += 1
        order = list(np.argsort(wins))
        removed = []
        for r in order:
            keep = [k for k in range(self.ant_.shape[0]) if k != r and k not in removed]
            ok, cur2 = self._try(X, y_idx, self.ant_[keep], self.con_[keep], cur)
            if ok:
                removed.append(r); cur = cur2; log.append(f"rule {r} removed")
        keep = [k for k in range(self.ant_.shape[0]) if k not in removed]
        self.ant_, self.con_ = self.ant_[keep], self.con_[keep]
        # (c) by redundancy: drop terms that are rarely the minimum in their rule
        mu = self.memberships(X); tau, arg = self._rule_activations(mu)
        cnt = np.zeros_like(self.ant_, dtype=float)
        for r in range(self.ant_.shape[0]):
            fired = tau[:, r] > 0
            cnt[r] = np.bincount(arg[fired, r], minlength=X.shape[1])
        cand = [(cnt[r, i], r, i) for r in range(self.ant_.shape[0])
                for i in range(X.shape[1]) if self.ant_[r, i] >= 0]
        for _, r, i in sorted(cand):
            if (self.ant_[r] >= 0).sum() <= 1:
                continue
            ant = self.ant_.copy(); ant[r, i] = -1
            ok, cur2 = self._try(X, y_idx, ant, self.con_, cur)
            if ok:
                self.ant_, cur = ant, cur2; log.append(f"term x{i} removed from rule {r}")
        # (d) by fuzziness: drop terms whose fuzzy set has the widest support
        width = self.C_ - self.A_
        cand = [(-width[i, self.ant_[r, i]], r, i) for r in range(self.ant_.shape[0])
                for i in range(X.shape[1]) if self.ant_[r, i] >= 0]
        for _, r, i in sorted(cand):
            if (self.ant_[r] >= 0).sum() <= 1:
                continue
            ant = self.ant_.copy(); ant[r, i] = -1
            ok, cur2 = self._try(X, y_idx, ant, self.con_, cur)
            if ok:
                self.ant_, cur = ant, cur2; log.append(f"term x{i} removed from rule {r} (fuzziness)")
        self._dedupe()
        self.prune_log_ = log

    # ------------------------------------------------------------------ #
    def _loss_and_error(self, X, y_idx):
        mu = self.memberships(X)
        tau, _ = self._rule_activations(mu)
        o = self._class_outputs(tau)
        Y = np.eye(self.n_classes_)[y_idx]
        mse = float(((Y - o) ** 2).sum(axis=1).mean())
        pred = o.argmax(axis=1); pred[o.max(axis=1) <= 0] = -1
        return mse, float((pred != y_idx).mean())

    def _record(self, X, y_idx):
        """Learning curve: sum-of-squares output error (the quantity the
        heuristic reduces) and error rate, on training and validation data."""
        tr = self._loss_and_error(X, y_idx)
        row = {"phase": self._phase, "train_loss": tr[0], "train_error": tr[1]}
        if self._val is not None:
            va = self._loss_and_error(*self._val)
            row.update(val_loss=va[0], val_error=va[1])
        self.curve_.append(row)

    def decision_score(self, X):
        """Score for the second class in [0, 1] (for ROC curves)."""
        o = self.decision_function(X)
        return o[:, 1] / (o.sum(axis=1) + 1e-12)

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        counts = np.bincount(y_idx)
        self.w_ = (len(y_idx) / (len(counts) * counts)) if self.class_weight == "balanced" else np.ones(len(counts))
        self.curve_ = []; self._phase = "fuzzy set learning"
        self._val = None
        if X_val is not None:
            self._val = (np.asarray(X_val, float), np.searchsorted(self.classes_, y_val))
        self.n_classes_ = len(self.classes_)
        self._init_partitions(X)
        self.init_params_ = (self.A_.copy(), self.B_.copy(), self.C_.copy())
        self._learn_rules(X, y_idx)
        self.rules_before_pruning_ = self.ant_.shape[0]
        self.history_ = self._train_fuzzy_sets(X, y_idx, self.epochs)
        self.train_errors_before_pruning_ = min(self.history_)
        self.rules_text_before_pruning_ = (self.ant_.copy(), self.con_.copy())
        if self.prune:
            self._prune(X, y_idx)
            self._phase = "retraining after pruning"
            self.history_post_ = self._train_fuzzy_sets(X, y_idx, self.retrain_epochs)
        self.train_errors_ = self._n_errors(X, y_idx)
        return self

    # ------------------------------------------------------------------ #
    @property
    def n_rules_(self):
        return int(self.ant_.shape[0])

    @property
    def used_variables_(self):
        return sorted(set(np.where((self.ant_ >= 0).any(axis=0))[0].tolist()))

    def rules_as_text(self, feature_names, class_names=None):
        names = TERM_NAMES.get(self.n_sets, [f"T{j}" for j in range(self.n_sets)])
        class_names = class_names or [str(c) for c in self.classes_]
        lines = []
        for r in range(self.n_rules_):
            conds = [f"{feature_names[i]} is {names[self.ant_[r, i]]}"
                     for i in range(len(feature_names)) if self.ant_[r, i] >= 0]
            lines.append(f"R{r + 1}: IF " + (" AND ".join(conds) if conds else "TRUE")
                         + f" THEN {class_names[self.con_[r]]}")
        return lines
