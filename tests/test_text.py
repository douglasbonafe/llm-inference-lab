"""Tokenizer pipeline: round-trip fidelity and hand-off to the decoder."""

import pytest

from inference_lab.model import ModelConfig, TinyDecoder
from inference_lab.text import CORPUS, generate_text, train_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    """BPE tokenizer trained on the built-in corpus."""
    return train_tokenizer(CORPUS, vocab_size=300)


def test_encode_decode_roundtrip(tokenizer):
    text = "Attention reads the cache, then writes one new row."
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_are_configured(tokenizer):
    assert tokenizer.eos_token == "<eos>"
    assert len(tokenizer) <= 300


def test_generate_text_continues_prompt(tokenizer):
    model = TinyDecoder(
        ModelConfig(
            vocab_size=len(tokenizer),
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            max_seq_len=64,
            seed=0,
        )
    )
    assert generate_text(model, tokenizer, "KV cache", 8).startswith("KV cache")
