"""Text normalization, tokenization, and lexical comparison helpers."""

from __future__ import annotations

import html
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import nltk
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, wordpunct_tokenize
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NLTK_DIR = Path(os.getenv("NLTK_DATA", PROJECT_ROOT / "data" / "cache" / "nltk"))


def ensure_nltk_resources() -> None:
    """Download the small NLTK data resources needed by this book if absent."""
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(NLTK_DIR))
    for resource, package in (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, download_dir=str(NLTK_DIR), quiet=True, raise_on_error=True)


def normalization_stages(text: str) -> dict[str, str]:
    """Return each documented text-cleaning stage for a single review."""
    original = str(text)
    lower = original.lower()
    without_html = re.sub(r"<[^>]*>", " ", html.unescape(lower))
    without_urls = re.sub(r"(?:https?://|www\.)\S+", " URLTOKEN ", without_html)
    without_mentions = re.sub(r"(?<!\w)@[\w.-]+", " MENTIONTOKEN ", without_urls)
    hashtags_as_words = re.sub(r"(?<!\w)#([\w_]+)", r" \1 ", without_mentions)
    punctuation_and_numbers = re.sub(r"[^a-z\s]", " ", hashtags_as_words)
    normalized = re.sub(r"\s+", " ", punctuation_and_numbers).strip()
    return {
        "original": original,
        "lowercase": lower,
        "html_removed": without_html,
        "urls_normalized": without_urls,
        "mentions_normalized": without_mentions,
        "hashtags_preserved_as_terms": hashtags_as_words,
        "punctuation_and_numbers_removed": punctuation_and_numbers,
        "whitespace_normalized": normalized,
    }


def normalize_text(text: str) -> str:
    return normalization_stages(text)["whitespace_normalized"]


def vocabulary_size(texts: Iterable[str]) -> int:
    return len({token for text in texts for token in wordpunct_tokenize(str(text).lower())})


def normalization_vocabulary_report(texts: Iterable[str], *, sample_size: int = 5000) -> pd.DataFrame:
    """Measure lexical vocabulary change after each normalization stage."""
    sample = list(texts)[:sample_size]
    stage_names = list(normalization_stages("").keys())
    stage_corpora = {name: [] for name in stage_names}
    for text in sample:
        for name, value in normalization_stages(text).items():
            stage_corpora[name].append(value)
    baseline = None
    rows = []
    for stage, corpus in stage_corpora.items():
        vocab = vocabulary_size(corpus)
        if baseline is None:
            baseline = vocab
        rows.append(
            {"stage": stage, "vocabulary_size": vocab,
             "change_from_raw": int(vocab - baseline),
             "relative_change_from_raw": float((vocab - baseline) / max(baseline, 1))}
        )
    return pd.DataFrame(rows)


def tokenization_comparison(
    train_texts: Iterable[str],
    test_texts: Iterable[str],
    *,
    sample_size: int = 10_000,
    test_size: int = 5_000,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit four tokenization strategies on training text and measure held-out OOV."""
    train = [normalize_text(text) for text in list(train_texts)[:sample_size]]
    test = [normalize_text(text) for text in list(test_texts)[:test_size]]
    rows = []
    token_cache: dict[str, object] = {}

    tokenizers = {
        "word-level": (lambda text: wordpunct_tokenize(text)),
        "sentence-level": (lambda text: sent_tokenize(text, language="english")),
        "character-level": (lambda text: list(text.replace(" ", ""))),
    }
    for name, tokenizer in tokenizers.items():
        train_tokens = [token for text in train for token in tokenizer(text)]
        test_tokens = [token for text in test for token in tokenizer(text)]
        vocabulary = set(train_tokens)
        rows.append(
            {"strategy": name, "vocabulary_size": len(vocabulary),
             "test_oov_rate": sum(token not in vocabulary for token in test_tokens) / max(len(test_tokens), 1),
             "mean_sequence_length": float(np.mean([len(tokenizer(text)) for text in test]))}
        )
        token_cache[name] = {"train": train_tokens, "test": test_tokens, "vocabulary": vocabulary}

    bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.decoder = decoders.BPEDecoder()
    trainer = trainers.BpeTrainer(
        vocab_size=8000,
        min_frequency=2,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]"],
    )
    bpe.train_from_iterator(train, trainer=trainer, length=len(train))
    unk_id = bpe.token_to_id("[UNK]")
    bpe_encodings = [bpe.encode(text) for text in test]
    bpe_ids = [token for encoding in bpe_encodings for token in encoding.ids]
    rows.append(
        {"strategy": "BPE subword", "vocabulary_size": bpe.get_vocab_size(),
         "test_oov_rate": sum(token == unk_id for token in bpe_ids) / max(len(bpe_ids), 1),
         "mean_sequence_length": float(np.mean([len(encoding.ids) for encoding in bpe_encodings]))}
    )
    token_cache["BPE subword"] = bpe
    return pd.DataFrame(rows), token_cache


def stemming_lemmatization_comparison(
    train_texts: Iterable[str], *, sample_size: int = 10_000
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Calculate lexical collision rates and provide train-only transformed corpora."""
    texts = [normalize_text(text) for text in list(train_texts)[:sample_size]]
    tokens = [word for text in texts for word in wordpunct_tokenize(text)]
    ensure_nltk_resources()
    stemmers = {
        "Porter": lambda word: PorterStemmer().stem(word),
        "Snowball": lambda word: SnowballStemmer("english").stem(word),
        "WordNet lemmatizer": lambda word: WordNetLemmatizer().lemmatize(word),
    }
    outputs = {}
    rows = []
    for name, transform in stemmers.items():
        vocab = sorted(set(tokens))
        transformed_vocab = [transform(token) for token in vocab]
        collision_rate = 1 - len(set(transformed_vocab)) / max(len(vocab), 1)
        outputs[name] = [" ".join(transform(word) for word in wordpunct_tokenize(text)) for text in texts]
        rows.append(
            {"method": name, "original_vocabulary": len(vocab),
             "transformed_vocabulary": len(set(transformed_vocab)),
             "collision_rate": float(collision_rate)}
        )
    return pd.DataFrame(rows), outputs


def word_tokens(text: str) -> list[str]:
    return wordpunct_tokenize(normalize_text(text))


def train_word2vec_sgns(
    texts: Iterable[str],
    *,
    vector_size: int = 100,
    window: int = 5,
    negative_samples: int = 5,
    epochs: int = 5,
    max_pairs: int = 160_000,
    batch_size: int = 2_048,
    min_count: int = 5,
    random_state: int = SEED,
) -> tuple[np.ndarray, list[str], dict[str, int | float]]:
    """Train Word2Vec skip-gram with negative sampling on training text only.

    Positive center/context pairs are sampled with a seeded bounded sampler; the
    learned input embeddings are returned in alphabetical vocabulary order.
    """
    import torch
    from torch import nn
    from torch.nn import functional as functional

    if min(vector_size, window, negative_samples, epochs, max_pairs, batch_size, min_count) < 1:
        raise ValueError("Word2Vec parameters must all be positive integers.")

    corpus = [word_tokens(text) for text in texts]
    counts = Counter(token for sentence in corpus for token in sentence)
    vocabulary = sorted(token for token, count in counts.items() if count >= min_count)
    if len(vocabulary) < 2:
        raise ValueError("Word2Vec needs at least two tokens meeting min_count.")
    word_to_index = {word: index for index, word in enumerate(vocabulary)}
    sequences = [
        np.fromiter((word_to_index[token] for token in sentence if token in word_to_index), dtype=np.int64)
        for sentence in corpus
    ]
    offsets = np.cumsum([0, *(len(sentence) for sentence in sequences)], dtype=np.int64)
    total_tokens = int(offsets[-1])
    if total_tokens < 2:
        raise ValueError("Word2Vec needs at least two in-vocabulary training tokens.")

    rng = np.random.default_rng(random_state)
    centers = np.empty(max_pairs, dtype=np.int64)
    contexts = np.empty(max_pairs, dtype=np.int64)
    pair_count = 0
    attempts = 0
    max_attempts = max_pairs * 20
    sentence_ends = offsets[1:]
    while pair_count < max_pairs and attempts < max_attempts:
        attempts += 1
        flat_position = int(rng.integers(total_tokens))
        sentence_index = int(np.searchsorted(sentence_ends, flat_position, side="right"))
        sentence = sequences[sentence_index]
        position = flat_position - int(offsets[sentence_index])
        radius = int(rng.integers(1, window + 1))
        start = max(0, position - radius)
        stop = min(len(sentence), position + radius + 1)
        candidate_count = stop - start - 1
        if candidate_count < 1:
            continue
        context_position = int(rng.integers(candidate_count)) + start
        if context_position >= position:
            context_position += 1
        centers[pair_count] = sentence[position]
        contexts[pair_count] = sentence[context_position]
        pair_count += 1
    if pair_count < max_pairs:
        centers = centers[:pair_count]
        contexts = contexts[:pair_count]

    torch.manual_seed(random_state)
    torch.set_num_threads(1)
    center_embedding = nn.Embedding(len(vocabulary), vector_size, sparse=True)
    context_embedding = nn.Embedding(len(vocabulary), vector_size, sparse=True)
    nn.init.uniform_(center_embedding.weight, -0.5 / vector_size, 0.5 / vector_size)
    nn.init.zeros_(context_embedding.weight)
    optimizer = torch.optim.SparseAdam(
        [center_embedding.weight, context_embedding.weight], lr=0.025
    )
    distribution = np.asarray([counts[token] for token in vocabulary], dtype=np.float64) ** 0.75
    distribution /= distribution.sum()
    torch_rng = np.random.default_rng(random_state + 1)

    for epoch in range(epochs):
        order = np.random.default_rng(random_state + epoch + 2).permutation(pair_count)
        for batch_start in range(0, pair_count, batch_size):
            batch_indices = order[batch_start:batch_start + batch_size]
            batch_centers = torch.from_numpy(centers[batch_indices])
            batch_contexts = torch.from_numpy(contexts[batch_indices])
            negatives = torch.from_numpy(
                torch_rng.choice(
                    len(vocabulary),
                    size=(len(batch_indices), negative_samples),
                    replace=True,
                    p=distribution,
                ).astype(np.int64, copy=False)
            )
            center_vectors = center_embedding(batch_centers)
            positive_scores = (center_vectors * context_embedding(batch_contexts)).sum(dim=1)
            negative_vectors = context_embedding(negatives)
            negative_scores = (center_vectors.unsqueeze(1) * negative_vectors).sum(dim=2)
            loss = -(
                functional.logsigmoid(positive_scores).mean()
                + functional.logsigmoid(-negative_scores).sum(dim=1).mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    vectors = center_embedding.weight.detach().cpu().numpy().astype(np.float32, copy=True)
    if not np.isfinite(vectors).all():
        raise FloatingPointError("Word2Vec produced non-finite embedding values.")
    metadata: dict[str, int | float] = {
        "vocabulary_size": len(vocabulary),
        "training_tokens": total_tokens,
        "positive_pairs": pair_count,
        "vector_size": vector_size,
        "window": window,
        "negative_samples": negative_samples,
        "epochs": epochs,
    }
    return vectors, vocabulary, metadata


def top_terms_by_label(
    texts: Iterable[str], labels: Iterable[int], *, top_n: int = 50
) -> pd.DataFrame:
    """Return the most frequent normalized terms per label."""
    rows = []
    for label in sorted(set(labels)):
        counts: Counter[str] = Counter()
        for text, observed_label in zip(texts, labels, strict=False):
            if observed_label == label:
                counts.update(word_tokens(text))
        rows.extend(
            {"label": label, "rank": rank, "term": term, "count": count}
            for rank, (term, count) in enumerate(counts.most_common(top_n), start=1)
        )
    return pd.DataFrame(rows)
