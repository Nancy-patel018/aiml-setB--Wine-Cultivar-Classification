# Wine Cultivar Classification

## Dataset
scikit-learn Wine dataset via `sklearn.datasets.load_wine()`.
178 samples, 13 numerical features and 3 cultivar classes.
Official documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html

## Requirements
Python 3.10 or later.
Install: `pip install -r requirements.txt`

## Train
Run all cells in `Wine_Cultivar_Classification_Set_B.ipynb`.
The notebook creates `model.joblib` and `predict.py`.

## Predict
`python predict.py VALUE1 VALUE2 VALUE3 VALUE4 VALUE5 VALUE6 VALUE7 VALUE8 VALUE9 VALUE10 VALUE11 VALUE12 VALUE13`

Feature order:
alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines, proline

## Results
Selected model: Logistic Regression
Mean training CV macro F1: 0.9796
Held-out test accuracy: 0.9722
Held-out test macro F1: 0.9710

## Validation
80/20 stratified split with random_state=42. Five-fold StratifiedKFold with shuffle=True and random_state=42. Preprocessing is fitted inside pipelines.

## Limitations
This is a relatively small dataset; metrics have sampling uncertainty and may not generalize to different data sources or measurement conditions.
