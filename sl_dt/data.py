"""Seeded synthetic "sign language video feature" dataset.

Each sample is a 48-d feature vector (think of it as the pooled embedding of a
short hand-sign clip) drawn around one of 32 class prototypes, with per-class
noise.  A few classes use near-identical prototypes (visually similar gestures)
and a few use larger noise (sloppier signs) -- these are the classes the
teacher itself struggles with, which lets the dashboard exercise requirement 7.
"""

import hashlib
import numpy as np


def _build_prototypes(rng, num_classes, dim, data):
    proto = rng.normal(size=(num_classes, dim))
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    for a, b in data.near_confusions:
        # b becomes visually very similar to a but not identical
        proto[b] = 0.78 * proto[a] + 0.22 * proto[b]
        proto[b] /= np.linalg.norm(proto[b])
    return np.ascontiguousarray(proto, dtype=np.float32)


def _sigmas(num_classes, data):
    sig = np.full(num_classes, data.base_sigma)
    for c in data.hard_classes:
        sig[c] *= data.hard_sigma_mult
    return sig.astype(np.float32)


def make_split(seed, n, data, proto, sig):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, data.num_classes, size=n).astype(np.int64)
    # every class represented, shuffled
    y[: data.num_classes] = np.arange(data.num_classes)
    y = rng.permutation(y)
    noise = rng.normal(size=(n, data.dim)).astype(np.float32)
    x = proto[y] * data.center + noise * sig[y, None]
    return x.astype(np.float32), y


def make_dataset(data):
    """Returns a dict with train/val features+labels and normalisation stats.

    Normalisation is fitted on the *unaugmented* training set and is part of
    the dataset (not the teacher cache): augmentations are applied before
    normalisation, so augmented and clean samples share the same statistics.
    """
    pseed = data.seed * 7 + 3
    tseed = data.seed * 7 + 5
    rng = np.random.default_rng(pseed)
    proto = _build_prototypes(rng, data.num_classes, data.dim, data)
    sig = _sigmas(data.num_classes, data)

    x_tr, y_tr = make_split(tseed, data.n_train, data, proto, sig)
    x_va, y_va = make_split(tseed + 1, data.n_val, data, proto, sig)

    mean = x_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_tr.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0

    def norm(x):
        return ((x - mean) / std).astype(np.float32)

    ds = {
        "param_seed": pseed,
        "train_split_seed": tseed,
        "x_train": norm(x_tr),
        "y_train": y_tr,
        "x_val": norm(x_va),
        "y_val": y_va,
        "x_train_raw": x_tr.astype(np.float32),
        "x_val_raw": x_va.astype(np.float32),
        "mean": mean,
        "std": std,
        "proto_raw": np.ascontiguousarray(proto * data.center),
        "proto": norm(proto * data.center),
        "sigma": sig,
    }
    return ds


def sample_rng(split_seed, index):
    """Independent generator for one sample's augmentation."""
    s = int((split_seed * 1_000_003 + index * 91_733) & 0xFFFFFFFF)
    return np.random.default_rng(s)


def augment_batch(x_raw, idx, data, split_seed):
    """Augment a batch of raw (unnormalised) samples.

    Corruption is a *function of the sample's own augmented features* so that
    no statistic of the clean sample (position, norm...) can be recovered
    exactly -- the teacher cache for this augmentation is truly keyed by the
    augmented instance.
    """
    out = np.array(x_raw[idx], dtype=np.float32, copy=True)
    flip_mask = np.zeros(len(idx), dtype=bool)
    shift_mask = np.zeros(len(idx), dtype=bool)
    scale_mask = np.zeros(len(idx), dtype=bool)
    noise_mask = np.zeros(len(idx), dtype=bool)
    for j, i in enumerate(idx):
        rng = sample_rng(split_seed, int(i))
        d = data.dim
        if rng.random() < data.aug_flip_p:
            half = d // 2
            out[j, :half] = -out[j, :half]
            flip_mask[j] = True
        if rng.random() < data.aug_shift_p:
            shift = rng.normal(size=d) * data.aug_shift_scale
            out[j] += shift.astype(np.float32)
            shift_mask[j] = True
        if rng.random() < data.aug_scale_p:
            lo, hi = data.aug_scale_range
            s = float(rng.uniform(lo, hi))
            out[j] *= np.float32(s)
            scale_mask[j] = True
        if rng.random() < data.aug_noise_p:
            s = data.aug_noise_scale
            n = rng.normal(size=d).astype(np.float32) * np.float32(s)
            out[j] += n * np.float32(np.sqrt(np.mean(out[j] ** 2)) + 1e-6)
            noise_mask[j] = True
    return out, flip_mask, shift_mask, scale_mask, noise_mask


def augment_full(x_raw, data, split_seed):
    idx = np.arange(len(x_raw))
    return augment_batch(x_raw, idx, data, split_seed)[0]


def proto_predict(x_raw, proto_raw):
    d = ((x_raw[:, None, :] - proto_raw[None, :, :]) ** 2).sum(axis=-1)
    return d.argmin(axis=1)
