# Data Preprocessing Project

**Student:** Trịnh Tấn Phát · **MSSV:** 24127485<br>
**Course:** Data Mining and Applications — University of Science, VNU-HCMC

This book documents a reproducible comparison of preprocessing methods on one mixed-type tabular dataset and one labeled text corpus. The goal is to show how data quality, representation, and preprocessing choices affect statistical summaries and downstream feature usefulness.

## Research questions

1. How do missing-value, outlier, scaling, encoding, and feature-selection choices change analysis of NYC Airbnb listings and classification of listing `room_type`?
2. How do normalization, tokenization, lexical reduction, and vector representations change the measurable structure of IMDb sentiment reviews?

## Scope and evaluation

- The Airbnb dataset is an immutable public 2019 snapshot. It is split into stratified train and test partitions at 80/20 with `random_state=42` before supervised preprocessing. IDs and personal names are excluded from predictors.
- The IMDb source provides separate labeled train and test splits. The training split is used for vocabulary fitting and cross-validation; the test split is held for final comparisons.
- Heavy algorithms use fixed, seeded subsets whose sizes are reported. P-values are interpreted with effect sizes, plots, sample-size effects, and each test’s assumptions.

## Data sources

- [NYC Airbnb Open Data mirror on Hugging Face](https://huggingface.co/datasets/gradio/NYC-Airbnb-Open-Data), pinned to commit `d3a5563357d54263eac5e2a474551f31d587f250`.
- [IMDb reviews on Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb), pinned to commit `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.

The [README](../README.md) describes the environment and build steps. The final chapter discusses limitations and includes the project references.
