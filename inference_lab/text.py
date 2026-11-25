"""Text pipeline: a byte-level BPE tokenizer (``tokenizers``) exposed through
``transformers``, feeding the lab's greedy decoder.

The tokenizer is trained locally on :data:`CORPUS`, so nothing is downloaded.
"""

from __future__ import annotations

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from .model import TinyDecoder

CORPUS = [
    "The key-value cache stores keys and values for every past token.",
    "During decoding, each new token attends to the cache, not the whole prefix.",
    "Blockwise attention streams over key blocks and keeps a running softmax.",
    "Int8 weights use one scale per output channel, saving about 4x on weights.",
    "Latency, throughput and memory are measured separately: they trade off.",
    "A correct kernel matches the reference within a stated tolerance.",
    "Batching raises throughput but makes time to first token less predictable.",
    "Serving engines such as vLLM and SGLang schedule many sequences at once.",
    "Greedy decoding is deterministic, so cached and uncached outputs compare.",
]


def train_tokenizer(
    corpus: list[str], vocab_size: int = 512
) -> PreTrainedTokenizerFast:
    """Train a byte-level BPE tokenizer and wrap it for ``transformers``."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<eos>"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>"
    )


def generate_text(
    model: TinyDecoder,
    tokenizer: PreTrainedTokenizerFast,
    prompt: str,
    max_new_tokens: int,
) -> str:
    """Encode ``prompt``, decode greedily with the KV cache, and decode back to text."""
    ids = tokenizer.encode(prompt)
    return tokenizer.decode(model.generate(ids, max_new_tokens))
