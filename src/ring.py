"""Ring aggregation for Q-CMDP."""

import math
from collections.abc import Mapping
from numbers import Real

import torch


def _accumulate(total, value, name=""):
    if isinstance(value, Mapping):
        if total is None:
            total = dict.fromkeys(value)
        if total.keys() != value.keys():
            raise ValueError(f"Client bundle keys differ at {name}")
        for key, item in value.items():
            total[key] = _accumulate(total[key], item, f"{name}.{key}")
        return total
    angle = "q_weights" in name
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            raise TypeError(f"Expected floating point model parameter at {name}")
        if total is not None and (total[0] if angle else total).shape != value.shape:
            raise ValueError(f"Client tensor shapes differ at {name}")
        if angle:
            if total is None:
                return value.sin(), value.cos()
            total[0].add_(value.sin())
            total[1].add_(value.cos())
            return total
        return value.clone() if total is None else total.add_(value)
    if isinstance(value, Real):
        if angle:
            sine, cosine = total or (0.0, 0.0)
            return sine + math.sin(value), cosine + math.cos(value)
        return (total or 0.0) + float(value)
    raise TypeError(f"Unsupported value at {name}. Remove configuration before aggregation.")


def _finish(total, previous, n, momentum, name=""):
    if isinstance(total, Mapping):
        if previous is not None and total.keys() != previous.keys():
            raise ValueError(f"Previous model keys differ at {name}")
        return {
            k: _finish(v, None if previous is None else previous[k], n, momentum, f"{name}.{k}")
            for k, v in total.items()
        }
    if "q_weights" in name:
        # Interpolate on the shorter arc so that the -pi/pi boundary is continuous.
        sine, cosine = total
        if isinstance(sine, torch.Tensor):
            mean = torch.atan2(sine, cosine)
            if previous is not None and momentum:
                diff = mean - previous
                return previous + (1 - momentum) * torch.atan2(diff.sin(), diff.cos())
        else:
            mean = math.atan2(sine, cosine)
            if previous is not None and momentum:
                diff = mean - previous
                return previous + (1 - momentum) * math.atan2(math.sin(diff), math.cos(diff))
        return mean
    if isinstance(total, torch.Tensor):
        mean = total.div_(n)
        if previous is not None and momentum:
            mean.lerp_(previous, momentum)
        return mean.clamp_min_(0) if name.endswith("lagrange_multiplier") else mean
    mean = total / n
    if previous is not None and momentum:
        mean = (1 - momentum) * mean + momentum * previous
    return max(0.0, mean) if name.endswith("lagrange_multiplier") else mean


@torch.no_grad()
def ring_mean(bundles, previous, momentum):
    """Traverse the supplied active clients once, retaining one accumulator."""
    if not 0 <= momentum < 1:
        raise ValueError("Momentum must be in [0, 1)")
    total = None
    n = 0
    for n, bundle in enumerate(bundles, 1):
        total = _accumulate(total, bundle)
    if not n:
        return None
    return _finish(total, previous, n, momentum)
