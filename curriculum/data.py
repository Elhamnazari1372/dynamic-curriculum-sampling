"""Load dataset partitions and encode them as bytes."""

from __future__ import annotations

import shutil
import urllib.request
from typing import Iterable, Sequence

import numpy as np
import pyarrow.parquet as pq

from .config import DatasetSource


VOCAB_SIZE = 256
PAD = 0


def encode(texts: Sequence[str], seq_len: int) -> np.ndarray:
    """Encode texts as UTF-8 bytes, truncated or padded to ``seq_len + 1`` (inputs plus shifted targets)."""
    out = np.full((len(texts), seq_len + 1), PAD, dtype=np.uint8)
    for i, text in enumerate(texts):
        encoded = text.encode("utf-8")[: seq_len + 1]
        out[i, : len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
    return out


def ensure_downloaded(source: DatasetSource) -> None:
    if source.path.exists():
        return
    if source.url is None:
        raise FileNotFoundError(f"{source.path} does not exist and the dataset config gives no url")
    source.path.parent.mkdir(parents=True, exist_ok=True)
    partial = source.path.with_suffix(source.path.suffix + ".part")
    with urllib.request.urlopen(source.url, timeout=300) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.replace(source.path)


def load_partitions(source: DatasetSource, names: Iterable[str], seq_len: int) -> dict[str, np.ndarray]:
    """Return the encoded examples of each named partition."""
    names = list(names)
    ensure_downloaded(source)
    columns = {source.text_column} | {source.partitions[name].column for name in names}
    table = pq.read_table(source.path, columns=sorted(columns)).to_pandas()

    result = {}
    for name in names:
        bounds = source.partitions[name]
        values = table[bounds.column]
        mask = np.ones(len(table), dtype=bool)
        if bounds.min is not None:
            mask &= (values >= bounds.min).to_numpy()
        if bounds.max is not None:
            mask &= (values < bounds.max).to_numpy()
        texts = table.loc[mask, source.text_column].tolist()
        if not texts:
            raise ValueError(f"partition {name!r} of {source.path} matches no rows")
        result[name] = encode(texts, seq_len)
    return result
