"""Capture and replace spatial activations in an arbitrary PyTorch inference."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Site:
    name: str
    module: str
    index: int | None = None
    channel: int | None = None
    pre: bool = False

    def select(self, output):
        return output if self.index is None else output[self.index]


def with_sites(model, forward: Callable, slots):
    """Run forward() once, removing all hooks even if an intervention fails."""
    with ExitStack() as stack:
        for (path, before), callback in slots.items():
            module = model.get_submodule(path)
            if before:
                def pre_hook(module, inputs, call=callback):
                    return call(module, inputs, inputs)
                handle = module.register_forward_pre_hook(pre_hook)
            else:
                handle = module.register_forward_hook(callback)
            stack.callback(handle.remove)
        return forward()


def capture(model, forward, sites):
    captures = {}
    counts = Counter()
    slots = defaultdict(list)
    for site in sites:
        slots[site.module, site.pre].append(site)

    def hook(path):
        def save(_module, _inputs, output):
            counts[path] += 1
            cloned = {}
            for site in slots[path]:
                value = site.select(output)
                if value.ndim != 4 or value.shape[0] != 1:
                    raise ValueError(f"{site.name} output must be single NCHW")
                # Multiple sites can reuse one tensor. A clone survives later in-place operations.
                if site.index not in cloned:
                    cloned[site.index] = value.detach().clone()
                captures[site.name] = cloned[site.index]
        return save

    maps = with_sites(model, forward, {path: hook(path) for path in slots})
    if any(counts[path] != 1 for path in slots):
        raise RuntimeError("A selected site has an ambiguous call instance")
    return maps, {site.name: captures[site.name] for site in sites}


def supports(mask, exact_outside, hw):
    def pool(values):
        x = torch.from_numpy(values.astype(np.float32))
        return F.adaptive_avg_pool2d(x[None, None], hw)[0, 0].numpy()
    occupancy = pool(mask)
    clean = pool(exact_outside)
    area_count = max(1, int(np.rint(occupancy.sum())))
    # If a coarse grid underrepresents the edited area, keep its strongest
    # cell. Bound the ROI by available strictly outside control positions.
    outside = np.flatnonzero((occupancy == 0).ravel())
    count = min(area_count, len(outside), int((occupancy > 0).sum()))
    if count == 0:
        return None
    roi_idx = np.argsort(-occupancy.ravel(), kind="stable")[:count]
    # Select a compact, equal-area tile around the outside location farthest
    # from the ROI. Prefer cells with almost all pixels byte-identical.
    candidates = outside[clean.ravel()[outside] >= 0.95]
    if len(candidates) < count:
        candidates = outside
    distances = distance_transform_edt(occupancy == 0).ravel()
    best = candidates[np.argmax(distances[candidates])]
    row, col = divmod(int(best), hw[1])
    cursors, offsets = np.divmod(candidates, hw[1])
    ordering = np.argsort((cursors - row)**2 + (offsets - col)**2, kind="stable")
    control_idx = candidates[ordering[:count]]
    roi = np.zeros(occupancy.size, dtype=bool)
    control = np.zeros_like(roi)
    roi[roi_idx] = True
    control[control_idx] = True
    return {
        "roi": roi.reshape(hw), "outside": control.reshape(hw), "support_cells": count,
        "roi_occupancy_mean": float(occupancy.ravel()[roi_idx].mean()),
        "outside_exact_unchanged_mean": float(clean.ravel()[control_idx].mean()),
    }


def intervene(model, forward, site, donor, region):
    selector = torch.as_tensor(region, device=donor.device).view(1, 1, *region.shape)
    calls = 0

    def patch(_module, _inputs, output):
        nonlocal calls
        calls += 1
        value = site.select(output)
        if value.shape != donor.shape:
            raise ValueError(f"receiver and donor shape differ at {site.name}")
        if site.channel is None:
            replacement = torch.where(selector, donor, value)
        else:
            replacement = value.clone()
            channel = slice(site.channel, site.channel + 1)
            replacement[:, channel] = torch.where(selector, donor[:, channel], value[:, channel])
        if site.index is None:
            return replacement
        altered = list(output)
        altered[site.index] = replacement
        return tuple(altered) if isinstance(output, tuple) else altered

    result = with_sites(model, forward, {(site.module, site.pre): patch})
    if calls != 1:
        raise RuntimeError(f"expected exactly one patch at {site.name}, got {calls}")
    return result
