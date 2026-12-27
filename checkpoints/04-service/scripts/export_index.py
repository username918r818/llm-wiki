"""Run from the trained ML.ipynb namespace. See README for the exact call."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]


def export_index(
    rows: list[dict[str, Any]],
    cleaned: list[str],
    vectors: NDArray[np.float32],
    head: Any,
    weight: float,
    corpus_sha256: str,
    revision: str,
) -> None:
    if head.activation != "relu" or head.out_activation_ != "logistic":
        raise ValueError("This export requires a ReLU hidden layer and a sigmoid output.")
    passages = [
        (r["doc_id"], r["chunk_id"], r["citation"], body[:600])
        for r, body in zip(rows, cleaned, strict=True)
    ]
    np.savez_compressed(
        ROOT / "artifacts" / "search.npz",
        passages=np.asarray(passages),
        vectors=vectors,
        w1=head.coefs_[0],
        b1=head.intercepts_[0],
        w2=head.coefs_[1],
        b2=head.intercepts_[1],
        weight=weight,
        corpus_sha256=corpus_sha256,
        revision=revision,
    )


def export_reference(
    queries: list[tuple[str, str, str]],
    documents: list[str],
    scores: NDArray[np.float32],
) -> None:
    # Freeze the original notebook's ranking independently of the HTTP implementation.
    cases = [
        {"query": q, "target": target, "top": [documents[i] for i in order[:10]]}
        for (q, target, _), order in zip(
            queries, np.argsort(-scores, axis=1, kind="stable"), strict=True
        )
    ]
    (ROOT / "tests" / "reference.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
