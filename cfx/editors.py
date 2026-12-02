"""Concept editors for embeddings: each gives, per concept k, a direction d_k in embedding
space; an edit of strength s moves x to x + s * d_k.

JointRidge (the method): ridge regression of the embedding on all concepts at once,
    x ~ m + (c - m_c) B, so B[k] is concept k's partial effect with the other concepts
    held fixed. d_k = B[k]: s = 1 is the effect of switching concept k from 0 to 1.
    The edit x + (c' - c) B keeps the residual x - m - (c - m_c) B, i.e. everything the
    concepts do not explain (the "identity"), exactly.
MeanDifference: d_k = mean(x | c_k = 1) - mean(x | c_k = 0), the marginal effect
    (= ridge on concept k alone); carries along whatever co-occurs with k.
CAV: the weight vector of a logistic regression for concept k on the standardized
    embeddings, mapped back to embedding space and scaled to the norm of MeanDifference's
    direction, so strengths are comparable.
"""

import torch


class JointRidge:
    def __init__(self, penalty: float = 1e-3):
        self.penalty = penalty  # times the mean eigenvalue of the concept Gram matrix

    def fit(self, x: torch.Tensor, c: torch.Tensor) -> "JointRidge":
        self.mean_x, self.mean_c = x.mean(0), c.mean(0)
        cc = c - self.mean_c
        gram = cc.T @ cc
        reg = self.penalty * gram.trace() / len(gram)
        self.B = torch.linalg.solve(gram + reg * torch.eye(len(gram)).to(gram), cc.T @ (x - self.mean_x))
        return self

    def direction(self, k: int) -> torch.Tensor:
        return self.B[k]

    def edit(self, x: torch.Tensor, c_old: torch.Tensor, c_new: torch.Tensor) -> torch.Tensor:
        return x + (c_new - c_old) @ self.B


class MeanDifference:
    def fit(self, x: torch.Tensor, c: torch.Tensor) -> "MeanDifference":
        positive = c > 0.5
        self.D = torch.stack([x[positive[:, k]].mean(0) - x[~positive[:, k]].mean(0) for k in range(c.shape[1])])
        return self

    def direction(self, k: int) -> torch.Tensor:
        return self.D[k]


class CAV:
    def __init__(self, steps: int = 300, weight_decay: float = 1e-4):
        self.steps, self.weight_decay = steps, weight_decay

    def fit(self, x: torch.Tensor, c: torch.Tensor) -> "CAV":
        mean, std = x.mean(0), x.std(0).clamp_min(1e-8)
        z = ((x - mean) / std).float()
        targets = (c > 0.5).float()
        reference = MeanDifference().fit(x, c).D
        directions = []
        for k in range(c.shape[1]):
            w = torch.zeros(z.shape[1], requires_grad=True, device=z.device)
            b = torch.zeros(1, requires_grad=True, device=z.device)
            optimizer = torch.optim.LBFGS([w, b], max_iter=self.steps, line_search_fn="strong_wolfe")

            def closure():
                optimizer.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, targets[:, k]) + self.weight_decay * w.square().sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            d = w.detach().double() / std  # gradient of the logit in embedding space
            directions.append(d / d.norm() * reference[k].norm())
        self.D = torch.stack(directions)
        return self

    def direction(self, k: int) -> torch.Tensor:
        return self.D[k]


class StreamingConceptStats:
    """Sufficient statistics of (embedding, concepts) pairs, accumulated batch by batch, for
    data too large to hold at once (e.g. 1024 x 1152 patch tokens per image, flattened).
    `ridge` gives exactly JointRidge's B (same penalty definition); `mean_difference`
    MeanDifference's D for binary concepts."""

    def __init__(self, dim: int, n_concepts: int, device="cuda"):
        f64 = dict(dtype=torch.float64, device=device)
        self.n = 0
        self.sx, self.sc = torch.zeros(dim, **f64), torch.zeros(n_concepts, **f64)
        self.scc, self.sxc = torch.zeros(n_concepts, n_concepts, **f64), torch.zeros(n_concepts, dim, **f64)

    def add(self, x: torch.Tensor, c: torch.Tensor) -> None:
        x, c = x.flatten(1).double(), c.double().to(x.device)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sc += c.sum(0)
        self.scc += c.T @ c
        self.sxc += c.T @ x

    def ridge(self, penalty: float = 1e-3, concepts: list[int] | None = None, absolute: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """mean_x, mean_c, B (len(concepts) x dim): x ~ mean_x + (c - mean_c) B, the ridge on
        the subset `concepts` (all if None) of the accumulated concepts. The penalty is relative
        (penalty x the mean diagonal of the subset's Gram matrix) unless `absolute` is given."""
        idx = torch.arange(len(self.sc), device=self.sc.device) if concepts is None else torch.as_tensor(concepts, device=self.sc.device)
        mean_x, mean_c = self.sx / self.n, self.sc[idx] / self.n
        gram = self.scc[idx][:, idx] - self.n * torch.outer(mean_c, mean_c)
        cross = self.sxc[idx] - self.n * torch.outer(mean_c, mean_x)
        reg = penalty * gram.trace() / len(gram) if absolute is None else absolute
        return mean_x, mean_c, torch.linalg.solve(gram + reg * torch.eye(len(gram)).to(gram), cross)

    def relative_penalty_value(self, penalty: float = 1e-3, concepts: list[int] | None = None) -> float:
        """The absolute penalty that ridge(penalty, concepts) uses (to hold it fixed across subsets)."""
        idx = torch.arange(len(self.sc), device=self.sc.device) if concepts is None else torch.as_tensor(concepts, device=self.sc.device)
        mean_c = self.sc[idx] / self.n
        gram = self.scc[idx][:, idx] - self.n * torch.outer(mean_c, mean_c)
        return float(penalty * gram.trace() / len(gram))

    def _cross(self, concepts: list[int]) -> torch.Tensor:
        idx = torch.as_tensor(concepts, device=self.sc.device)
        mean_x, mean_c = self.sx / self.n, self.sc[idx] / self.n
        return self.sxc[idx] - self.n * torch.outer(mean_c, mean_x)  # n_c x dim, centred cross-products

    def procrustes(self, concepts: list[int]) -> torch.Tensor:
        """Supervised orthogonal Procrustes directions (DiDAE, Bender et al. 2026): the
        orthonormal map closest to the label cross-covariance, Omega = U V^T from the thin SVD
        of M^T = Z^T S; returned as rows (n_c x dim, orthonormal) = U V^T of M = U S V^T
        (computed by SVD, float64: stable when M M^T is near-singular). Rank-deficient M
        (a concept with no cross-covariance) is rejected: its direction is undefined."""
        m = self._cross(concepts).double()
        u, sv, vh = torch.linalg.svd(m, full_matrices=False)
        if not sv.max() > 0 or sv.min() <= sv.max() * max(m.shape) * torch.finfo(m.dtype).eps:
            raise ValueError(f"procrustes: cross-covariance of concepts {concepts} is rank deficient (singular values {sv.tolist()})")
        return (u @ vh).to(self.sxc.dtype)

    def projection(self, target: int, nuisance: list[int]) -> torch.Tensor:
        """InterFaceGAN-style conditional direction: the target's marginal regression direction
        with the span of the nuisance concepts' marginal directions projected out (dim).
        Constant nuisance concepts are skipped; rows are normalised before the rank decision
        (span, not scale, matters); float64."""
        var = lambda j: float(self.scc[j, j] - self.sc[j] ** 2 / self.n)  # noqa: E731
        if not var(target) > 0:
            raise ValueError(f"projection: target concept {target} is constant")
        d = (self._cross([target])[0] / var(target)).double()
        rows = [self._cross([j])[0].double() / var(j) for j in nuisance if var(j) > 0]
        rows = [r / r.norm() for r in rows if r.norm() > 0]
        if not rows:
            return d.to(self.sxc.dtype)
        n = torch.stack(rows)
        _, sv, vh = torch.linalg.svd(n, full_matrices=False)
        basis = vh[sv > sv.max() * max(n.shape) * torch.finfo(n.dtype).eps]
        out = d - (basis @ d) @ basis
        if out.norm() <= d.norm() * 1e-6:
            raise ValueError(f"projection: target {target} lies in the span of the nuisance directions (unidentifiable)")
        return out.to(self.sxc.dtype)

    def mean_difference(self) -> torch.Tensor:
        """D (n_concepts x dim): mean(x | c_k = 1) - mean(x | c_k = 0); binary concepts only."""
        n_pos = self.sc[:, None]
        return self.sxc / n_pos - (self.sx[None] - self.sxc) / (self.n - n_pos)

    def state_dict(self) -> dict:
        return {"n": self.n, "sx": self.sx, "sc": self.sc, "scc": self.scc, "sxc": self.sxc}

    def load_state_dict(self, state: dict) -> "StreamingConceptStats":
        self.n = state["n"]
        for k in ("sx", "sc", "scc", "sxc"):
            setattr(self, k, state[k].to(getattr(self, k).device))
        return self
