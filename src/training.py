import torch, numpy as np
import torch.nn.functional as F
class DiceCELoss(torch.nn.Module):
    """Masked Soft Dice + Cross-Entropy loss for imbalanced thin-wall segmentation."""

    def __init__(self, dice_weight: float = 0.65, ce_weight: float = 0.35, fg_weight: float = 1.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.fg_weight = fg_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != -100
        if not valid.any():
            return logits.sum() * 0.0

        weight = torch.tensor([1.0, self.fg_weight], device=logits.device, dtype=logits.dtype)
        ce = F.cross_entropy(logits, target, weight=weight, ignore_index=-100)

        probs = torch.softmax(logits, dim=1)[:, 1]
        tgt = torch.where(valid, target, torch.zeros_like(target)).float()
        v = valid.float()
        dims = tuple(range(1, probs.ndim))
        inter = (probs * tgt * v).sum(dim=dims)
        den = (probs * v).sum(dim=dims) + (tgt * v).sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (den + 1.0)).mean()
        return self.dice_weight * dice_loss + self.ce_weight * ce


def _foreground_crop(x: torch.Tensor, y: torch.Tensor, crop_shape: tuple[int, ...], rng: np.random.Generator):
    """Extract a foreground-biased random crop for training efficiency and balance."""
    spatial = x.shape[1:]
    if all(s <= c for s, c in zip(spatial, crop_shape)):
        return x, y
    target_shape = tuple(min(s, c) for s, c in zip(spatial, crop_shape))
    fg_coords = torch.nonzero(y[0] > 0, as_tuple=False)
    starts = []
    use_fg = len(fg_coords) > 0 and rng.random() < 0.85
    center = fg_coords[int(rng.integers(0, len(fg_coords)))].tolist() if use_fg else None
    for d, (s, cs) in enumerate(zip(spatial, target_shape)):
        if s == cs:
            starts.append(0)
        elif center is not None:
            jitter = int(rng.integers(-cs // 4, cs // 4 + 1))
            lo = max(0, min(s - cs, center[d] - cs // 2 + jitter))
            starts.append(lo)
        else:
            starts.append(int(rng.integers(0, s - cs + 1)))
    slices = (slice(None),) + tuple(slice(st, st + cs) for st, cs in zip(starts, target_shape))
    if not (y[slices] != -100).any():
        center = fg_coords[int(rng.integers(len(fg_coords)))].tolist()
        starts = [min(max(0, c - n // 2), s - n) for c,n,s in zip(center,target_shape,spatial)]
        slices = (slice(None),) + tuple(slice(i,i+n) for i,n in zip(starts,target_shape))
    return x[slices], y[slices]


def _augment_sample(x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator):
    """Apply label-preserving spatial flip and photometric intensity augmentation."""
    if rng.random() < 0.5:
        flip_dim = -1
        x = torch.flip(x, dims=(flip_dim,))
        y = torch.flip(y, dims=(flip_dim,))
    if rng.random() < 0.7:
        scale = float(rng.uniform(0.85, 1.15))
        shift = float(rng.uniform(-0.08, 0.08))
        gamma = float(rng.uniform(0.82, 1.22))
        x = torch.clamp(x, 0.0, 1.0) ** gamma
        x = torch.clamp(x * scale + shift, 0.0, 1.0)
    if rng.random() < 0.4:
        noise = torch.randn_like(x) * float(rng.uniform(0.005, 0.025))
        x = torch.clamp(x + noise, 0.0, 1.0)
    return x, y


def _pad_collate(batch):
    xs, ys, cases, sps = zip(*batch)
    if len(xs) == 1 or len({x.shape for x in xs}) == 1:
        return torch.stack(xs, 0), torch.stack(ys, 0), list(cases), list(sps)
    ndim = xs[0].ndim - 1
    max_dims = [max(x.shape[d + 1] for x in xs) for d in range(ndim)]
    pxs, pys = [], []
    for x, y in zip(xs, ys):
        pads = []
        for d in reversed(range(ndim)):
            pads.extend([0, max_dims[d] - x.shape[d + 1]])
        pxs.append(torch.nn.functional.pad(x, pads, value=0.0))
        pys.append(torch.nn.functional.pad(y, pads, value=-100))
    return torch.stack(pxs, 0), torch.stack(pys, 0), list(cases), list(sps)




