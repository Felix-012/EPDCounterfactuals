"""Evaluators for edited embeddings, independent of the editors: fitted on a separate
split of real embeddings, and non-linear, so a linear edit cannot satisfy them merely by
construction.

MLPProbe: a small MLP (one hidden layer) predicting the 14 CheXpert labels (or the
    covariates of cfx.covariates, as soft targets) from an embedding; trained on the
    evaluator split; NaN targets are masked out of the loss.
KNNLabels: the label share among the k nearest real embeddings (cosine) of the
    evaluator split.
XRVClassifier: torchxrayvision DenseNet (densenet121-res224-all, trained on several public
    CXR datasets) on decoded images; the image-level evaluator, independent of every editor.
identity: cosine similarity between the edited and the original embedding, and
    self-retrieval: is the original still the nearest real test embedding to the edit?
"""

import torch
import torch.nn.functional as F


class MLPProbe:
    def __init__(self, hidden: int = 512, epochs: int = 200, lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = 0):
        self.hidden, self.epochs, self.lr, self.weight_decay, self.seed = hidden, epochs, lr, weight_decay, seed

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "MLPProbe":
        torch.manual_seed(self.seed)
        self.mean, self.std = x.mean(0), x.std(0).clamp_min(1e-8)
        z, t = ((x - self.mean) / self.std).float(), y.float()
        self.net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], self.hidden), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                       torch.nn.Linear(self.hidden, y.shape[1])).to(z.device)  # fmt: skip
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        known = ~t.isnan()  # NaN targets (unknown covariates) are left out of the loss
        t = t.nan_to_num(0)
        for _ in range(self.epochs):  # full batch: a few thousand rows
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.net(z), t, reduction="none")
            ((loss * known).sum() / known.sum()).backward()
            optimizer.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(((x - self.mean) / self.std).float())).double()


class KNNLabels:
    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "KNNLabels":
        self.center = x.mean(0)
        self.x, self.y = F.normalize(x - self.center, dim=-1), y.double()
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        sim = F.normalize(x - self.center, dim=-1) @ self.x.T
        return self.y[sim.topk(self.k, dim=1).indices].mean(1)


def identity(edited: torch.Tensor, original: torch.Tensor, gallery: torch.Tensor, index: torch.Tensor) -> dict:
    """edited, original: m x d (row i edits original row i); gallery: n x d real test
    embeddings; index: m positions of the originals in the gallery."""
    center = gallery.mean(0)
    cos = F.cosine_similarity(edited - center, original - center, dim=-1)
    sim = F.normalize(edited - center, dim=-1) @ F.normalize(gallery - center, dim=-1).T
    self_top1 = (sim.argmax(1) == index).double()
    return {"cosine to original": float(cos.mean()), "original is nearest": float(self_top1.mean())}


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank-based AUROC (Mann-Whitney), ties at their average rank."""
    labels = labels.bool()
    order = scores.argsort()
    ranks = torch.empty_like(scores, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    for value in scores.unique():  # average ranks of ties
        tied = scores == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class XRVClassifier:
    """Pathology probabilities of torchxrayvision's densenet121-res224-all for images in [0, 1]
    (n x 3 x H x W, any size; converted to grey, resized to 224)."""

    def __init__(self, device: str = "cuda", weights: str = "densenet121-res224-all"):
        import torchxrayvision as xrv

        self.model = xrv.models.DenseNet(weights=weights).to(device).eval()
        self.pathologies = [p for p in self.model.pathologies if p]
        self.index = [i for i, p in enumerate(self.model.pathologies) if p]

    @staticmethod
    def _input(images: torch.Tensor) -> torch.Tensor:
        grey = images.float().mean(1, keepdim=True)
        grey = F.interpolate(grey, size=(224, 224), mode="area")
        return (grey * 2 - 1) * 1024  # xrv expects [-1024, 1024]

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(self._input(images))[:, self.index].double()

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> torch.Tensor:
        """n x 1024 penultimate DenseNet features (for a Frechet distance on CXR features)."""
        return self.model.features2(self._input(images)).double()


def frechet_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (rows = samples)."""
    import scipy.linalg

    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = torch.cov(a.T).cpu().numpy(), torch.cov(b.T).cpu().numpy()
    root = scipy.linalg.sqrtm(cov_a @ cov_b)
    root = root[0] if isinstance(root, tuple) else root
    trace = float(cov_a.trace() + cov_b.trace() - 2 * root.real.trace())
    return float((mu_a - mu_b).square().sum()) + trace


def bootstrap(values: torch.Tensor, n: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile interval of the mean of per-image values."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(values), (n, len(values)), generator=g)
    means = values.cpu()[idx].mean(1)
    return [float(means.quantile(0.025)), float(means.quantile(0.975))]


def at_level(curve: list[tuple[float, dict]], level: float, keys: tuple = ("target shift", "related |shift|", "unrelated |shift|", "lpips to reconstruction")) -> dict | None:
    """curve: [(strength, metrics)] in increasing strength, metrics incl. "target shift".
    Linear interpolation of `keys` (from strength 0, where every change is 0) where the
    mean target shift first reaches level; None if it never does."""
    previous = (0.0, {k: 0.0 for k in keys})
    for s, m in curve:
        if m["target shift"] >= level:
            t = (level - previous[1]["target shift"]) / max(m["target shift"] - previous[1]["target shift"], 1e-12)
            out = {k: previous[1][k] + t * (m[k] - previous[1][k]) for k in previous[1]}
            out["strength"] = previous[0] + t * (s - previous[0])
            return out
        previous = (s, m)
    return None
