# Comparative report and conclusions

## Project question

Preprocessing choices can change both the data we see and the predictive signal a model can use. This project measures those changes on two complementary problems: predicting NYC Airbnb `room_type` from mixed tabular attributes, and classifying IMDb reviews as positive or negative. The goal is to choose transformations from measured evidence, while keeping held-out data out of fitting and documenting assumptions that limit interpretation.

The full method outputs, plots, and five-fold validation results are generated in the preceding chapters. The source snapshot, environment, and exact build command are recorded in the [project README](../README.md).

## Experimental design

| Branch | Data and task | Fit/evaluation boundary | Expensive analysis sample |
| --- | --- | --- | --- |
| Tabular | 2019 NYC Airbnb listings; three-class `room_type` prediction | Stratified 80/20 split, seed 42; preprocessing and supervised feature selection are fitted within training folds where applicable; final imbalance comparison uses the untouched test fold | Imputation, outliers, scaling, and encoding use seeded training subsets of at most 10,000 or 5,000 rows; feature selection uses a proportional 5,000-row training sample |
| Text | IMDb labeled movie reviews; negative/positive sentiment | Provided 25,000-row training and 25,000-row test splits; vocabularies, BPE, Word2Vec, TF-IDF, classifiers, and dimensionality reduction are fitted on training data only | Chapter-specific stratified samples are fixed at seed 42 and reported next to their measurements; the embedding comparison uses 7,000 training and 5,000 held-out test reviews |

The sources are pinned to immutable Hub revisions and each downloaded data file is checked against its SHA-256 digest before analysis. These checks make source drift fail visibly instead of silently changing the experiment.

## How to read the comparisons

| Analysis | Evidence reported | Decision rule and caveat |
| --- | --- | --- |
| Missing values | Per-feature missing rate, missingness matrix, Little’s statistic for numeric columns, and predictor associations with each missingness indicator | Little’s test evaluates an MCAR null under restrictive multivariate-normal assumptions. A small p-value is evidence against MCAR for the tested numeric subset; association tests suggest observed-data structure but do not prove MAR or MNAR. |
| Imputation | RMSE on three seeded repetitions where 10% of observed `reviews_per_month` values are hidden; categorical mode recovery accuracy | Lower RMSE indicates better reconstruction for the synthetic MCAR masks. This does not establish the true mechanism behind naturally missing review activity. |
| Outliers | Detection rate, pairwise Jaccard overlap, and KS statistic/median shift after excluding each detector’s flagged rows | Methods encode different notions of unusualness. KS p-values are sensitive to sample size and the post-selection comparison is descriptive, not an independent hypothesis test. |
| Scaling | Median within-class variance and median Levene p-value across numeric features, with distribution plots | Scaling changes units and geometry; it does not create information. Levene significance is not a ranking of predictive quality. |
| Encoding and feature selection | Encoded dimension counts, sampled VIF/rank diagnostics, five-fold macro-F1 by selector and feature count, tree importance, RFE, PCA, and t-SNE | Cross-fitted target encoding is used to reduce target leakage. VIF is calculated on a bounded encoded sample; singular matrices are marked rank-deficient. PCA/t-SNE are visual summaries and are not model validation. |
| Text normalization and tokenization | Per-stage vocabulary change; word, sentence, character, and train-fitted BPE vocabulary, held-out OOV rate, and sequence length | OOV is measured against training vocabulary. Sentence boundaries and characters are not directly comparable units to words or subwords. Cleaning may erase punctuation, negation, or intensity cues. |
| Lexical reduction | Stop-word vocabulary, mean term/label mutual information, five-fold Naive Bayes macro-F1; stemming/lemmatization collision rate and five-fold Logistic Regression macro-F1 | A transformation is useful only when compression helps the task without materially removing class signal. WordNet uses its default noun part of speech, so its comparison is deliberately simple. |
| Representations | Dimensions, sparsity, same/different-label cosine, label silhouette, seeded t-SNE, Word2Vec summary, K-Means silhouette, and held-out Linear SVM macro-F1 | Silhouette depends on a distance metric and sample; t-SNE geometry is not a quantitative classifier result. The pretrained Sentence Transformer is pinned to an immutable model commit and compared with TF-IDF on the same seeded examples. |

### Metrics used

For artificially hidden numeric values, reconstruction quality is measured by

$$
\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}.
$$

For two outlier detectors with flagged sets $A$ and $B$, overlap is

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

For an encoded feature $j$, variance inflation is $\mathrm{VIF}_j=1/(1-R_j^2)$, where $R_j^2$ comes from predicting that feature from the remaining encoded columns. Rank deficiency makes the corresponding VIF unbounded. Text OOV rate is the number of held-out tokens absent from the training vocabulary divided by the number of held-out tokens; type-token ratio is unique normalized tokens divided by all tokens. The Zipf fit is $\log f(r)=a-s\log r$ over the first 5,000 frequency-ranked terms. Silhouette for an item is $(b-a)/\max(a,b)$, where $a$ is its mean within-cluster distance and $b$ the smallest mean distance to another cluster.

The analysis chapters show the actual values beside each method. In particular, feature selection and model comparisons report macro-F1 so that a majority class cannot dominate the score. Precision, recall, and one-vs-rest macro ROC-AUC are also reported for the conditional tabular resampling experiment.

## Cross-branch conclusions

### Tabular branch: NYC Airbnb

| Question | Measured result | Decision supported by this run |
| --- | --- | --- |
| Where is data missing? | `last_review` and `reviews_per_month` are each missing in 10,052/48,895 rows (20.6%). Little’s numeric-subset statistic is 3,968.58 with 7 degrees of freedom; the p-value is below `2.23e-308` at float64 precision. | Reject MCAR for this numeric subset. Treat the result as a diagnostic: skewed Airbnb features do not satisfy Little’s multivariate-normal assumptions, and this test cannot classify MAR versus MNAR. |
| Which numeric imputer best reconstructs hidden values? | On three seeded 10% MCAR masks, k-NN with k=10 has RMSE 1.2712 ± 0.0636; MICE has 1.4559 ± 0.0669; the mean has 1.6414 ± 0.0665. Categorical mode accuracy ranges from 44.0% to 45.2%. | k-NN(10) is the best tested reconstruction method for `reviews_per_month`; do not generalize the artificial-mask ranking to naturally missing values or other columns. |
| Do outlier methods agree? | IQR flags 9.5% of the seeded sample and has median KS statistic 0.0307; DBSCAN flags 0.28% and has median KS 0.0006. The methods produce substantially different rates. | Do not delete every flagged listing. Investigate extreme prices and nights in context; many may be valid market observations. |
| Which feature-selection results are strongest? | On the 5,000-row training sample, RFE with 30 features reaches five-fold macro-F1 0.482 ± 0.015. ANOVA F with 10 features reaches 0.476; mutual information with 10 reaches 0.474. | RFE is the best of the tested selectors on this sample, but the small differences and validation spread do not establish a universal ranking. |
| What does encoding do to dimensionality and collinearity? | One-hot expands the categoricals to 188 columns and is rank-deficient in the VIF sample. Frequency encoding uses 2 columns (median VIF 1.16); binary encoding uses 8 (1.21); cross-fitted target encoding uses 6 but has median VIF about 511. | Prefer one-hot when model compatibility matters and the expanded sparse matrix is acceptable. Target encoding is compact but its encoded columns remain strongly collinear in this diagnostic. |
| Does resampling improve the `room_type` baseline? | The training class ratio is 21.90:1. On the untouched test fold, no sampler gives macro-F1 0.498 and macro ROC-AUC 0.798; SMOTE gives 0.489 and 0.779; random undersampling gives 0.405 and 0.689. SMOTE raises macro recall from 0.502 to 0.614 while lowering macro precision from 0.598 to 0.517. ADASYN cannot generate samples for the observed class geometry and is recorded as unavailable. | Keep the unresampled logistic-regression baseline when macro-F1 is the objective. SMOTE may be considered when higher recall is preferred, with its precision/F1 trade-off made explicit. These conclusions apply to this split and estimator. |

The tabular task predicts `room_type`; it does not predict price or booking demand and does not support causal claims. Scaling, PCA, and t-SNE outputs are diagnostic comparisons rather than independent evidence of predictive performance.

### Text branch: IMDb

| Question | Measured result | Decision supported by this run |
| --- | --- | --- |
| Do review lengths differ by sentiment? | Mann–Whitney p=0.655 and rank-biserial effect −0.0033 on the 25,000 training reviews. | The word-count difference is not practically meaningful in this corpus; length alone is not a useful sentiment cue here. |
| What does normalization remove? | The training-sample vocabulary falls from 52,626 to 50,698 types (−3.7%) after the documented cleanup stages. Word-level held-out OOV is 1.3%; BPE is 0%; character OOV is 0%; sentence-as-token OOV is 99.8%. | Word-level and BPE tokenization generalize better than treating whole sentences as atomic tokens. Character and sentence sequence lengths use different units, so compare their metrics cautiously. |
| Does stop-word removal help? | On the fixed balanced sample, full vocabulary size falls from 37,608 to 37,465; the classifier uses a capped 8,000-feature matrix. Five-fold Naive Bayes macro-F1 rises from 0.8244 to 0.8382, while mean term-label mutual information falls from 0.000420 to 0.000399. | Stop-word removal slightly improves this capped Naive Bayes baseline despite a small reduction in average mutual information. Preserve negation and intensity cues and re-evaluate before using this as a default. |
| Which lexical reduction is best? | Snowball reduces vocabulary by 33.4% and reaches logistic-regression macro-F1 0.8750; Porter reduces it by 32.5% and reaches 0.8748; WordNet reduces it by 10.7% and reaches 0.8728. | Snowball is marginally best on the fixed sample, but the scores are close. Choose it for compression only if the modest gain is worth losing distinctions between word forms. |
| Which representation best classifies the held-out sample? | TF-IDF 1–2 grams with a linear SVM reaches macro-F1 0.8696 on 5,000 held-out reviews; the pinned 384-dimensional Sentence Transformer reaches 0.8178. K-Means silhouette is 0.0059 for TF-IDF and 0.0517 for sentence embeddings. | Keep TF-IDF as the task baseline: it has better held-out classification at much lower representation complexity. The higher embedding silhouette means tighter unsupervised clusters in this sample, not better sentiment prediction. |
| Does mean Word2Vec capture sentiment separation? | The 100-dimensional SGNS document means have same-label cosine 0.9592, different-label cosine 0.9595, and label silhouette 0.0167. Zipf’s fitted log-log slope is −1.142 over 5,000 ranked terms. | These mean Word2Vec vectors show little sentiment separation in this setup. The result is consistent with TF-IDF being the stronger measured baseline for this task. |

All representation comparisons use 7,000 seeded training reviews and the same 5,000 seeded held-out reviews. The Sentence Transformer is externally pretrained, while Word2Vec and TF-IDF are fitted only to the sampled training reviews. The high embedding silhouette is an unsupervised cluster metric and should not be compared numerically with label silhouette or macro-F1.

## Limitations

- The Airbnb mirror is a historical 2019 snapshot. It is geographically and temporally narrow, and a listing-level random split may place related listings or hosts on both sides. `room_type` can be associated with location and price, but that association is not a causal explanation.
- The target is imbalanced and the conditional resampling comparison is evaluated once on a held-out split. Results depend on this split, the selected predictors, logistic-regression model, and documented 3:1 trigger; they do not establish universal superiority of a sampler.
- Artificial MCAR masks make imputation error measurable but may not resemble why Airbnb review fields are missing. Missingness diagnostics cannot distinguish MAR from MNAR without additional information.
- Detection rates depend on the chosen log transform, thresholds, neighborhood sizes, DBSCAN radius, and sample. Removing flagged records can discard legitimate rare listings.
- IMDb is an English movie-review corpus with balanced benchmark splits. It does not represent all sentiment domains, languages, or current review distributions. The test split is reserved for final comparisons, but the project contains no independent external test corpus.
- BPE and Word2Vec are trained on fixed samples. The Sentence Transformer uses a pretrained model whose web-scale training corpus and objective differ from the task-specific training corpus; runtime and resource requirements also differ.
- Statistical significance can be driven by large sample size. P-values are interpreted alongside effect sizes and plots, and many exploratory association tests are adjusted with Benjamini–Hochberg false-discovery-rate control.

## Reproducibility and publication

The Python 3.11 environment is fully resolved in `uv.lock`; `requirements.txt` is an alternate pinned installation. Dataset/model revisions, random seeds, bounded sample sizes, and cache locations are visible in the source. From a clean checkout, run:

```bash
uv sync --locked --python 3.11
uv run --locked jupyter book build --html --execute --execute-parallel 1
```

The GitHub Actions workflow executes the same full book build before publishing the static artifact. For a repository Pages site, MyST uses `BASE_URL=/<repository>` so page links and static assets resolve below the repository suffix.

## References

1. HCMUS CS Teaching Assistants. [Data preprocessing project statement](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/).
2. Inside Airbnb. [New York City data portal](https://insideairbnb.com/get-the-data/); historical data mirror: [NYC Airbnb Open Data on Hugging Face](https://huggingface.co/datasets/gradio/NYC-Airbnb-Open-Data), commit `d3a5563357d54263eac5e2a474551f31d587f250`.
3. Maas, A. L. et al. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL.
4. IMDb benchmark snapshot: [stanfordnlp/imdb on Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb), commit `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.
5. Little, R. J. A. (1988). [A Test of Missing Completely at Random for Multivariate Data with Missing Values](https://doi.org/10.1080/01621459.1988.10478722). *Journal of the American Statistical Association*, 83(404), 1198–1202.
6. scikit-learn. [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html), [feature selection](https://scikit-learn.org/stable/modules/feature_selection.html), and [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) user guides.
7. imbalanced-learn. [User guide](https://imbalanced-learn.org/stable/user_guide.html).
8. Hugging Face. [IMDb dataset loading](https://huggingface.co/docs/datasets/loading) and [Hub file download](https://huggingface.co/docs/huggingface_hub/guides/download).
9. Sentence Transformers. [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
10. Project Jupyter. [Jupyter Book documentation](https://jupyterbook.org/stable/) and MyST. [Deploying a site to GitHub Pages](https://mystmd.org/guide/deployment-github-pages).
11. Mikolov, T. et al. (2013). [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546). SGNS reference.
12. Gensim contributors. [Issue #3665: BLAS dot product of −1.0 is treated as an exception in Word2Vec](https://github.com/piskvorky/gensim/issues/3665). The book uses a direct PyTorch SGNS implementation and records its parameters above.
