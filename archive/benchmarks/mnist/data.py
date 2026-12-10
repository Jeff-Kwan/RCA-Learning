"""Read verified MNIST IDX files and generate the shared training partitions."""

from dataclasses import dataclass
import gzip
from pathlib import Path
import struct

import numpy as np

from benchmarks.records import digest


FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
SPLITS = ("fit", "score", "validation")
FULL = (48_000, 6_000, 6_000)
SMOKE = (1_200, 300, 300)
SEED = 59


@dataclass(frozen=True, slots=True)
class Observations:
    images: np.ndarray
    labels: np.ndarray


def image_array(values):
    array = np.asarray(values)
    if array.ndim != 3 or array.shape[1:] != (28, 28) or array.dtype != np.uint8:
        raise ValueError("Expected an array of uint8 pixels shaped (N, 28, 28)")
    return array


def normalize(images):
    return image_array(images).reshape(-1, 784).astype(np.float32) * np.float32(1 / 255)


def idx(path, shape):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See benchmarks/mnist/README.md for the MNIST files.")
    if digest(path) != FILES[path.name]:
        raise ValueError(f"Incorrect MNIST archive checksum for {path.name}")
    with gzip.open(path, "rb") as stream:
        header = struct.unpack(">" + "I" * (len(shape) + 1), stream.read(4 * (len(shape) + 1)))
        if header != (0x800 + len(shape), *shape):
            raise ValueError(f"Unexpected IDX image or label format in {path.name}")
        values = np.frombuffer(stream.read(), dtype=np.uint8)
    return values.reshape(shape)


def load_pair(root, prefix, count):
    root = Path(root)
    return Observations(idx(root / f"{prefix}-images-idx3-ubyte.gz", (count, 28, 28)),
                        idx(root / f"{prefix}-labels-idx1-ubyte.gz", (count,)))


def training(root, seed, profile):
    all_rows = load_pair(root, "train", sum(FULL))
    permutation = np.random.default_rng(seed).permutation(len(all_rows.labels))
    partitions = np.split(permutation, np.cumsum(FULL)[:-1])
    if profile == "smoke":
        partitions = [ids[:limit] for ids, limit in zip(partitions, SMOKE, strict=True)]
    return {split: Observations(all_rows.images[ids], all_rows.labels[ids])
            for split, ids in zip(SPLITS, partitions, strict=True)}


def official_test(root):
    return load_pair(root, "t10k", 10_000)


def pilot_indices(n, quota, seed):
    if n <= quota:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=quota, replace=False))
