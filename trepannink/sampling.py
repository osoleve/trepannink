"""A categorical sampler with a replayable uniform variate and explicit support.

The ordering convention is descending logit, then ascending token ID. This
reference sampler does not promise seed compatibility with other engines.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Settings:
    temperature: float = 0.65
    top_p: float = 0.95

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("invalid temperature")
        if not 0 < self.top_p <= 1:
            raise ValueError("invalid top_p")


@dataclass
class Distribution:
    ids: object
    cdf: object

    def sample(self, uniforms):
        """One sort per state even for thousands of counterfactual draws."""
        import torch
        u = torch.as_tensor(uniforms, device=self.ids.device, dtype=self.cdf.dtype)
        if u.ndim != 1 or not u.numel() or not ((u >= 0) & (u < 1)).all().item():
            raise ValueError("expected a vector of uniforms in [0,1)")
        return self.ids[torch.searchsorted(self.cdf, u.contiguous(), right=True)].int()


def distribution(logits, settings):
    import torch
    if logits.ndim != 1 or not logits.numel() or not torch.isfinite(logits).all().item():
        raise ValueError("expected one finite logits vector")
    if settings.temperature == 0:
        return Distribution(logits.argmax().reshape(1), logits.new_ones(1,dtype=torch.float64))
    scores, ids = torch.sort(logits, descending=True, stable=True)
    probs = torch.softmax((scores.double() - scores[0]) / settings.temperature, dim=0)
    cdf = torch.cumsum(probs, dim=0)
    cdf /= cdf[-1].clone()
    if settings.top_p < 1:
        k = min(len(ids), 1 + int(torch.searchsorted(cdf, settings.top_p).item()))
        ids, cdf = ids[:k], cdf[:k]
        cdf /= cdf[-1].clone()
    return Distribution(ids, cdf)
