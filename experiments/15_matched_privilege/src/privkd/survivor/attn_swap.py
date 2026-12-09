"""Attention record/replay/temperature for FuseGATLocal (Survivor B).

Patches the module-global ``testbed_gfyolo.fuse_modules._masked_softmax``
(single call site, name "E30 attention").  All context managers restore the
original function on exit, including on exceptions.
"""
from __future__ import annotations

import contextlib

import torch


def _fm():
    import testbed_gfyolo.fuse_modules as fm
    return fm


class _Patch:
    def __init__(self):
        self.fm = _fm()
        self.orig = self.fm._masked_softmax
        self.counters: dict[str, int] = {}
        self.consumed: set = set()

    def _key(self, name):
        i = self.counters.get(name, 0)
        self.counters[name] = i + 1
        return (name, i)

    def restore(self):
        self.fm._masked_softmax = self.orig


@contextlib.contextmanager
def record_attn(store: dict):
    p = _Patch()

    def rec(logits, valid, name):
        out = p.orig(logits, valid, name)
        store[p._key(name)] = out.detach().clone()
        return out

    p.fm._masked_softmax = rec
    try:
        yield store
    finally:
        p.restore()


@contextlib.contextmanager
def replay_attn(store: dict):
    p = _Patch()

    def rep(logits, valid, name):
        key = p._key(name)
        if key not in store:
            raise KeyError(f"no recorded attention for {key}")
        ref = store[key]
        if ref.shape != logits.shape:
            raise ValueError(f"shape mismatch {ref.shape} vs {logits.shape}")
        p.consumed.add(key)
        return ref.to(logits.device)

    p.fm._masked_softmax = rep
    try:
        yield store
    finally:
        p.restore()
    if set(store) - p.consumed:
        raise AssertionError(f"unconsumed recorded attention: {set(store) - p.consumed}")


@contextlib.contextmanager
def temperature(T: float):
    p = _Patch()

    def temp(logits, valid, name):
        return p.orig(logits / float(T), valid, name)

    p.fm._masked_softmax = temp
    try:
        yield
    finally:
        p.restore()
