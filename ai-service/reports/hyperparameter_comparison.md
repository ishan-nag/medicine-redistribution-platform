# Hyperparameter Comparison

Grid search used 3-fold stratified cross-validation on the training split, scored by macro F1. Each selected configuration was then evaluated once on the held-out test split.

| Model | Grid | Best parameters | CV F1 macro | Test F1 macro | Test accuracy |
|---|---|---|---:|---:|---:|
| Decision Tree | max_depth=[8, 12, None], min_samples_leaf=[2, 5, 10] | max_depth=12, min_samples_leaf=10 | 0.8987 | 0.9079 | 0.9187 |
| Random Forest | max_depth=[None, 12], min_samples_leaf=[1, 2, 3] | max_depth=12, min_samples_leaf=1 | 0.9203 | 0.9266 | 0.9350 |
| Extra Trees | max_depth=[None, 12], min_samples_leaf=[1, 2, 3] | max_depth=None, min_samples_leaf=1 | 0.8922 | 0.9114 | 0.9225 |
| Gradient Boosting | n_estimators=[100, 200], learning_rate=[0.1], max_depth=[2, 3] | learning_rate=0.1, max_depth=3, n_estimators=200 | 0.9178 | 0.9274 | 0.9350 |
| Hist Gradient Boosting | max_iter=[100, 200], max_leaf_nodes=[15, 31] | max_iter=100, max_leaf_nodes=15 | 0.9212 | 0.9399 | 0.9463 |
| Logistic Regression | estimator__C=[0.1, 1, 10] | estimator__C=10 | 0.8679 | 0.8756 | 0.8925 |
