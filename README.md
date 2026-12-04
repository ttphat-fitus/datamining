# Data Preprocessing Project — HCMUS Data Mining

**Student:** Trịnh Tấn Phát<br>
**Student ID:** 24127485<br>
**GitHub:** [`ttphat-fitus/datamining`](https://github.com/ttphat-fitus/datamining)<br>
**GitHub Pages URL:** <https://ttphat-fitus.github.io/datamining/>

This repository is the source of one executable Jupyter Book for the Data Mining and Applications preprocessing project. It studies two required branches: tabular data (NYC Airbnb Open Data) and text data (IMDb sentiment reviews). The Airbnb task uses `room_type` as a multiclass target to compare how preprocessing affects useful feature signal.

## Data and provenance

- **NYC Airbnb Open Data, 2019:** 48,895 listings and 16 attributes. The public CSV mirror is pinned to Hugging Face revision `d3a5563357d54263eac5e2a474551f31d587f250`; the original dataset is attributed to Inside Airbnb and distributed through [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data). The loader verifies the CSV SHA-256 before reading it.
- **IMDb:** 25,000 labeled training reviews and 25,000 labeled test reviews from [Hugging Face `stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb), pinned to revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`. The loader verifies each parquet shard’s SHA-256. The unsupervised split is excluded.
- Raw files, NLTK assets, and model weights are downloaded into ignored cache folders. They are not committed to this repository.

## Environment

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). The exact resolved packages are recorded in `uv.lock`; `requirements.txt` is the fully pinned pip export.

```bash
uv sync --locked --python 3.11
```

For a pip-only setup:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Build the book

Run from the repository root. The first build downloads the pinned datasets and required NLTK resources; the Sentence Transformer chapter downloads its pinned model.

```bash
uv run --locked jupyter book build --html --execute --execute-parallel 1
```

For the project Pages path, set `BASE_URL=/datamining` before building. GitHub Actions sets this from the repository name automatically. The generated static site is written to `_build/html/`.

## Book chapters

1. `book/01_airbnb_eda.ipynb` — data audit, distribution tests, correlation, missingness, Little’s MCAR test.
2. `book/02_airbnb_preprocessing.ipynb` — imputation, outliers, scaling, encoding, feature selection, class balance.
3. `book/03_imdb_eda.ipynb` — corpus statistics, classwise vocabulary, Zipf analysis.
4. `book/04_imdb_text_preprocessing.ipynb` — normalization, tokenization, stop words, stemming, lemmatization.
5. `book/05_imdb_representations.ipynb` — BoW, TF-IDF, Word2Vec, Sentence Transformer, clustering and classification.
6. `book/report.md` — comparison, limitations, conclusions, and references.

Every quantitative result is generated from code in the source notebooks. The Airbnb train/test split is stratified with seed 42; the IMDb test split remains held out from fitting and feature selection.

## Publication

The workflow in `.github/workflows/deploy-pages.yml` builds the complete book and deploys it to GitHub Pages on pushes to `main`. Enable **Settings → Pages → GitHub Actions** in the personal repository. Submit only the final public URL in Moodle and keep it available through grading.
