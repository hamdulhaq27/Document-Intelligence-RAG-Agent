"""Text embeddings from a local BGE model, run with ONNX Runtime."""

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from tokenizers import Tokenizer

# BGE was trained with this sentence in front of questions, never documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512  # the model cannot read more than this
BATCH_SIZE = 32  # texts per model run; keeps memory use steady


class Embedder:
    """Turns text into vectors. Create it once: loading the model is slow."""

    def __init__(self, model_name: str, revision: str):
        # Downloaded on first use, then read from the local cache.
        tokenizer_path = hf_hub_download(model_name, "tokenizer.json", revision=revision)
        model_path = hf_hub_download(model_name, "onnx/model.onnx", revision=revision)

        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Return one vector per text, in the same order."""
        if not texts:
            raise ValueError("There is no text to embed.")
        batches = [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
        return np.concatenate([self._embed_batch(batch) for batch in batches])

    def embed_query(self, question: str) -> NDArray[np.float32]:
        """Return the vector for a user's question."""
        return self._embed_batch([QUERY_PREFIX + question])[0]

    def _embed_batch(self, texts: list[str]) -> NDArray[np.float32]:
        # 1. Tokenize: text becomes token ids, padded to equal length.
        encodings = self._tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        # 2. Run the model: shape is (texts, tokens, 384).
        token_vectors = self._session.run(None, inputs)[0]
        # 3. Pool: turn the token vectors into one vector per text.
        vectors = self._pool(token_vectors, inputs["attention_mask"])
        # 4. Normalize: scale every vector to length 1.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _pool(
        self, token_vectors: NDArray[np.float32], attention_mask: NDArray[np.int64]
    ) -> NDArray[np.float32]:
        """BGE keeps the first token, [CLS], which stands for the whole text."""
        return token_vectors[:, 0]
