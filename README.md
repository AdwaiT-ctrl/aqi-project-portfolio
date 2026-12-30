# Classifying daily air quality in Indian cities

**An RBF support vector machine correctly classified 3,358 of 3,702 city-days (90.71%) in the 2020 holdout.** The study compares seven classifiers using PM2.5, PM10, NO₂, CO, SO₂ and O₃ across 24 Indian cities. The target is whether the reported AQI reached 100 that day.

[Evaluation code](module3_models.py) · [Tests](test_portfolio.py) · [Exploratory analysis](ml_aqi_.py) · [Study report](index.html)

![Correlation matrix for the six pollutants](viz1_heatmap.png)

## Results on later dates

I used 12,308 complete city-days before January 2020 for training and 3,702 from January 1 through July 1, 2020 for evaluation. Each row gets equal weight. A positive example has AQI ≥ 100, a project threshold.

| Model | Accuracy | Missed positives | False positives |
| --- | ---: | ---: | ---: |
| Majority class from training | 42.81% | 0 | 2,117 |
| Logistic regression | 90.11% | 206 | 160 |
| Decision tree, depth 4 | 89.79% | 242 | 136 |
| Gaussian Naive Bayes | 84.14% | 537 | 50 |
| Multinomial Naive Bayes | 70.66% | 667 | 419 |
| Bernoulli Naive Bayes | 88.38% | 310 | 120 |
| Categorical Naive Bayes | 88.92% | 272 | 138 |
| RBF support vector machine | 90.71% | 191 | 153 |

The SVM caught 1,394 of 1,585 positive days. Logistic regression missed 15 more and is a useful simpler baseline. The distribution changed over time, so always predicting the training majority performed poorly.

### How did the SVM perform in new cities?

| City coverage in training | Correct classifications | Accuracy |
| --- | ---: | ---: |
| 22 cities with earlier observations | 3,134 / 3,449 | 90.87% |
| Aizawl and Kochi, absent from training | 224 / 253 | 88.54% |

The second group covers two cities. These figures describe the observed split and give a first check on how the classifier handles new locations.

The six measurements contribute to the index itself. Accuracy measures same-day classification on later dates. Removing incomplete rows excludes 13,521 of the 29,531 original observations and may bias city coverage.

## Run locally

For the static site alone, run `python3 -m http.server 8000 --bind 127.0.0.1` in this directory and open [localhost](http://127.0.0.1:8000/). Serve only a checkout without private files.

For the models, download `city_day.csv` from [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) into the project root. Tested with Python 3.14. The reference CSV has SHA-256 `0d84b21c3e4878bbad8df362f2ab05f61ad959538dddf5918e714077ed3c1847`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python module3_models.py
python module3_models.py --split random
```

The tests use synthetic data and require no credentials. The model command accepts `--data PATH`. It validates the schema, excludes incomplete rows, and fits transformations on training observations. The original stratified 75/25 split uses seed 42. The individual model pages and [archived ensemble results](module4_results_summary.json) describe earlier experiments and use different evaluation settings. The report also includes exploratory PCA, clustering and association rule figures.

## Other entry points

- `python ml_aqi_.py` regenerates the 15 PNGs in the current directory. Its mean filling is for descriptive charts only. Run in a separate directory containing the CSV to preserve the original images.
- `python collect_waqi.py` optionally collects a separate ten-city snapshot using an environment variable named `WAQI_TOKEN`. Set it through your local secret manager. Partial collections write successful rows to `waqi_city_data.csv` and return a failure status. The models never use this feed.
