# Home Credit Default Risk

This project predicts the probability that a loan applicant will have payment difficulties, as part of an in-class competition at GCI World 2026 based on Kaggle's 2018 Home Credit Default Risk. It combines domain-driven feature engineering with a rank-averaged ensemble of LightGBM, CatBoost and XGBoost. The metric is ROC-AUC.

## The problem

For each customer, estimate the probability of default (`TARGET` = 1) from application data.

## The data

A subset of the Kaggle data: 171,202 training rows with 32 explanatory features, including loan amounts, income, employment, demographics and external scores (`EXT_SOURCE_1` to `3`).

The data is **not included**. To run the notebook, place `train.csv` and `test.csv` in an `input/` folder next to it.

## Approach

- **Cleaning:** treated outliers in car age and the `DAYS_EMPLOYED` value 365243.
- **Ratios:** credit to income, annuity to income, credit term, credit to goods price and others.
- **External scores:** mean, spread, minimum, maximum, product and weighted sum.
- **Peer groups:** group frequencies and differences from the group mean, computed from training data only.
- **Neighbors:** out-of-fold target mean of the 300 nearest customers.
- **Models:** LightGBM, CatBoost and XGBoost with 5-fold stratified cross-validation and early stopping.
- **Ensemble:** rank average weighted 0.40, 0.35 and 0.25.

Feature engineering produced 74 columns.

## Results

Validation ROC-AUC by fold. The saved run output covers the first three of five folds.

| Fold | LightGBM | CatBoost | XGBoost |
|---|---|---|---|
| 1 | 0.75699 | 0.75833 | 0.75564 |
| 2 | 0.75897 | 0.75970 | 0.75871 |
| 3 | 0.76386 | 0.76471 | 0.76418 |

## Limitations and next steps

- The neighbor feature uses the same folds as model validation, so training rows can carry some information from the validation fold. Building it inside each model fold would remove this.
- Each validation fold is also used for early stopping, which can make scores slightly optimistic.
- Record a full five-fold run, including the blended score.
- Compare the blend weights and measure what each feature group adds.

## References

Sources and AI assistance are credited at the end of the notebook.
