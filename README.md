# Telco Customer Churn: Predicting Which Customers Leave

A classification project on the IBM Telco Customer Churn dataset. Given a customer's account and service details, the model predicts whether that customer will leave the company.

This project was set as coursework. The data preparation pipeline was taught in the course, and **my work was everything from the modelling onward**. This README covers that part.

## What I did

- Reviewed the prepared dataset before starting on the models: its shape, column types, missing values and class balance, to confirm what the models would actually be trained on.
- Trained and compared **nine classifiers** on the same balanced training set: Logistic Regression, Decision Tree, K-Nearest Neighbours, Gaussian Naive Bayes, Random Forest, Gradient Boosting, an RBF Support Vector Machine, and two ensembles built from the three strongest families, soft voting and stacking.
- Wrote a single evaluation function so every model is scored the same way, on accuracy, precision, recall, F1 and ROC-AUC.
- Scored every model once, on the held-out 20% of customers that none of them had seen.
- Read the results properly instead of stopping at the top of the table. Three different metrics produce three different winners, and the ensembles did not beat the best single model by a meaningful margin.
- Plotted and interpreted the confusion matrix and the ROC curves for the strongest models.

## Starting point

The earlier cells of the notebook prepare the data using the course pipeline. That work is not mine, and this README does not describe it.

What it hands over, and what everything below is measured on:

- 5,634 training rows, balanced to 4,139 stayed and 4,139 churned.
- 1,409 test rows, left at the real 26.5% churn rate, so the evaluation is against the world as it is.
- 30 features.

## Why accuracy is not the headline

73.5% of customers in this dataset stayed. A model that answers "stayed" for everyone therefore scores 73.5% accuracy while finding no churners at all, which is worse than useless to a retention team. Every model here is judged on precision, recall, F1 and ROC-AUC as well, and the results section explains what each one means in business terms.

## The models

| Model | Settings |
| --- | --- |
| Logistic Regression | `max_iter=1000` |
| Decision Tree | defaults, `random_state=42` |
| K-Nearest Neighbours | `n_neighbors=5` |
| Gaussian Naive Bayes | defaults |
| Random Forest | 300 trees, `random_state=42` |
| Gradient Boosting | defaults, `random_state=42` |
| Support Vector Machine | RBF kernel, `C=1`, `gamma="scale"`, `probability=True` |
| Voting | soft voting over Logistic Regression, Random Forest and Gradient Boosting |
| Stacking | the same three, with Logistic Regression as the meta-model and 5-fold internal cross-validation |

No hyperparameter tuning was done and the models were not cross-validated. Each is trained once and scored once, with fixed random seeds, so the numbers are reproducible by re-running the notebook.

## Results

Scores on the 1,409 test customers, sorted by ROC-AUC the way the notebook sorts them:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Voting (soft) | 0.7644 | 0.5430 | 0.7086 | 0.6148 | 0.8411 |
| Gradient Boosting | 0.7771 | 0.5647 | 0.7005 | 0.6253 | 0.8392 |
| Logistic Regression | 0.7317 | 0.4966 | 0.7861 | 0.6087 | 0.8360 |
| Random Forest | 0.7700 | 0.5661 | 0.5722 | 0.5691 | 0.8268 |
| Stacking | 0.7786 | 0.5871 | 0.5588 | 0.5726 | 0.8250 |
| Support Vector Machine | 0.7480 | 0.5177 | 0.7433 | 0.6103 | 0.8208 |
| Gaussian Naive Bayes | 0.6615 | 0.4314 | 0.8663 | 0.5760 | 0.8083 |
| K-Nearest Neighbours | 0.6984 | 0.4567 | 0.7193 | 0.5587 | 0.7684 |
| Decision Tree | 0.7225 | 0.4813 | 0.5856 | 0.5283 | 0.6786 |

How to read it:

- **The notebook ranks by ROC-AUC**, so soft voting comes first and the confusion matrix below is for soft voting. On F1 the best model is Gradient Boosting at 0.6253, and on accuracy it is Stacking at 0.7786. Three metrics, three winners.
- **The top three are effectively tied.** Voting, Gradient Boosting and Logistic Regression sit within 0.006 ROC-AUC of each other, and within 0.015 of the fourth. A gap that small on 1,409 test rows is not a real difference between models.
- **The ensembles did not earn their complexity.** Soft voting beats the best single model by 0.0019 ROC-AUC and loses to it on F1. Stacking is worse than plain Gradient Boosting on both. On this dataset and this feature set, combining models added nothing.
- **Logistic Regression is a strong baseline.** Second-highest recall at 0.7861, with none of the ensemble machinery.
- **Gaussian Naive Bayes catches the most churners and is the least precise.** It finds 87% of them, but more than half the customers it flags would have stayed.
- **Decision Tree is the weakest**, at 0.6786, which is what an unpruned tree on this data does.

![ROC curves for the four strongest models](roc-curves.png)

The curves confirm what the table says: the top four models sit almost on top of each other, and none of them separates from the pack.

## Reading the confusion matrix

Rows are what actually happened, columns are what the model predicted.

![Confusion matrix for soft voting](confusion-matrix.png)

|  | Predicted stayed | Predicted churned |
| --- | --- | --- |
| **Actually stayed** (1,035) | 812 | 223 |
| **Actually churned** (374) | 109 | 265 |

- **812 true negatives**: stayed, and left alone. Correct.
- **223 false positives**: would have stayed, flagged as a churn risk. The cost is a retention offer spent on someone who was not leaving.
- **109 false negatives**: churned, and missed. The cost is a customer lost with no attempt to keep them, which is usually the more expensive mistake.
- **265 true positives**: churned, and flagged in time to act.

From these four numbers the model catches 265 of the 374 customers who actually churned, a recall of 70.9%, and of the 488 it flags, 265 really do churn, a precision of 54.3%. Overall it gets 1,077 of 1,409 right, an accuracy of 76.4%. That looks modest next to the 73.5% a "nobody churns" rule would score, but that rule catches zero churners. This model catches 265.

## What I would do next

- **Cross-validate with SMOTE inside each fold.** Resampling before cross-validation inflates the scores, because synthetic copies of the same customer can land in both the training and validation folds. An imblearn pipeline keeps the sampler inside each fold and gives a more reliable estimate than a single hold-out split.
- **Tune the two strongest models.** A grid search over Gradient Boosting and Random Forest depth, learning rate and tree count would probably move the result more than any further ensembling.
- **Compare SMOTE against class weights and threshold tuning.** `class_weight="balanced"` avoids synthetic data entirely, and the 0.5 decision threshold is arbitrary: at a 26.5% base rate, lowering it trades precision for recall, which is the right trade if a missed churner costs more than a wasted offer.
- **Look at what drives the predictions.** Permutation importance or the Gradient Boosting feature importances would show whether contract type, tenure and payment method come out on top as expected.
- **Calibrate the probabilities** with `CalibratedClassifierCV` if the output is used as a risk score rather than a yes/no decision.
- **Replace `SVC(probability=True)`**, deprecated in scikit-learn 1.9, with `CalibratedClassifierCV(SVC(), ensemble=False)`.

## Files

| File | Contents |
| --- | --- |
| `telco_churn.ipynb` | The full notebook: course data preparation, then the models, ensembles and evaluation |
| `confusion-matrix.png` | The confusion matrix for soft voting, exported from the notebook |
| `roc-curves.png` | ROC curves for the four strongest models, exported from the notebook |
| `requirements.txt` | Pinned versions of the libraries the notebook was run with |
| `README.md` | This file |
| `.gitignore` | Keeps data files, virtual environments and model artefacts out of the repository |

The dataset is not in this repository; `.gitignore` keeps CSV files out. Download it from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) or [IBM's copy](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) and put it next to the notebook. The notebook reads it by name, `CSV_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"`, so nothing needs editing when the two sit together.
