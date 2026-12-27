import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

from .schemas import Hit

ROOT = Path(__file__).resolve().parents[1]
MODEL = "all-MiniLM-L6-v2 + MLP (drop, seed 11)"
FloatArray = NDArray[np.float32]


class SearchIndex:
    """Immutable CP3 corpus and trained head shared by requests."""

    def __init__(self, root: Path = ROOT) -> None:
        encoder = root / "encoder"
        manifest = json.loads((encoder / "manifest.json").read_bytes())
        for name, digest in manifest["files"].items():
            with (encoder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Corrupt encoder file: {name}")

        self.tokenizer = Tokenizer.from_file(str(encoder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(encoder / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        with np.load(root / "artifacts/search.npz", allow_pickle=False) as data:
            if data["revision"].item() != manifest["revision"]:
                raise ValueError("Encoder and corpus index were built with different revisions")
            self.vectors = data["vectors"]
            self.w1, self.b1 = data["w1"], data["b1"]
            self.w2, self.b2 = data["w2"], data["b2"]
            self.weight = float(data["weight"].item())
            self.passages = data["passages"].tolist()
            self.version = f"cp3-drop-11-{data['corpus_sha256'].item()[:12]}"

        pages = np.array([row[0] for row in self.passages])
        self.groups = [np.flatnonzero(pages == doc) for doc in np.unique(pages)]
        if len(pages) != len(self.vectors) or len(self.groups) < 10:
            raise ValueError("Incomplete search index")

    def embed(self, query: str) -> FloatArray:
        tokens = self.tokenizer.encode(query)
        features = {
            "input_ids": np.array([tokens.ids], dtype=np.int64),
            "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([tokens.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(None, {k: features[k] for k in self.inputs})[0]
        mask = features["attention_mask"][..., None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return np.asarray(pooled[0] / max(np.linalg.norm(pooled), 1e-12), dtype=np.float32)

    def search(self, query: str, top_k: int) -> list[Hit]:
        vector = self.embed(query)
        cosine = self.vectors @ vector
        # The head was trained on the best MiniLM passage of each page.
        best = np.array([ids[cosine[ids].argmax()] for ids in self.groups])
        candidates = self.vectors[best]
        features = np.concatenate([vector * candidates, np.abs(vector - candidates)], axis=1)
        hidden = np.maximum(0, features @ self.w1 + self.b1)
        logits = (hidden @ self.w2 + self.b2).ravel()
        probability = 1 / (1 + np.exp(-logits.clip(-80, 80)))
        scores = cosine[best] + self.weight * (probability - 0.5)

        hits = []
        for position in np.argsort(-scores, kind="stable")[:top_k]:
            doc_id, chunk_id, citation, excerpt = self.passages[best[position]]
            hits.append(
                Hit(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    citation=citation,
                    excerpt=excerpt,
                    score=float(scores[position]),
                )
            )
        return hits
