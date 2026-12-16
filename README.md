# Telco Customer Churn: Predicting Which Customers Leave

A classification project on the IBM Telco Customer Churn dataset. Given a customer's account and service details, the model predicts whether that customer will leave the company.

## What I did

This project was set as coursework. The data preparation pipeline was taught in the course; **my work was everything from the modelling onward**, and that is the part this README is about.

- Trained and compared **nine classifiers** on the same balanced training set: Logistic Regression, Decision Tree, K-Nearest Neighbours, Gaussian Naive Bayes, Random Forest, Gradient Boosting, an RBF Support Vector Machine, plus a soft-voting ensemble and a stacking ensemble.
- Wrote a single evaluation function so every model is scored the same way, on accuracy, precision, recall, F1 and ROC-AUC.
- Evaluated every model on the held-out 20% that no model had seen, and read the results properly rather than stopping at the highest accuracy: three different metrics produce three different winners, and the ensembles did not beat the best single model by anything meaningful.
- Plotted and interpreted the confusion matrix and the ROC curves for the strongest models.

Applying the course pipeline meant getting its order right, because it is easy to fit a step on the whole dataset and quietly leak the test set. Sections 1 to 7 below describe that preparation, with the reasoning for each step; section 8 onward is the modelling work.

## Dataset

- IBM Telco Customer Churn sample dataset, 7,043 customers and 21 columns, one row per customer.
- Public copies: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and [IBM's copy on GitHub](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv). The two files hold the same data under different names (`WA_Fn-UseC_-Telco-Customer-Churn.csv` on Kaggle, `Telco-Customer-Churn.csv` on GitHub).
- Columns cover three groups: customer demographics (gender, senior citizen, partner, dependents), account details (tenure, contract, paperless billing, payment method, monthly charges, total charges) and subscribed services (phone, multiple lines, internet, online security, online backup, device protection, tech support, streaming TV, streaming movies).
- Target: `Churn`. 1,869 customers left (26.5%) and 5,174 stayed (73.5%).
- Two data problems are handled in the notebook: `TotalCharges` is stored as text, and 11 of its values are blank.

## The problem

This is binary classification with imbalanced classes. Because 73.5% of customers stayed, a model that answers "stayed" for every customer scores 73.5% accuracy and finds no churners at all. Accuracy on its own is close to useless here, so the notebook reports precision, recall, F1 and ROC-AUC as well, and the results section explains what each one means for a retention team.

## Approach

The steps below follow the order of the notebook's own sections. Sections 1 to 7 are the data preparation pipeline from the course, described here so the modelling results can be read in context. Section 8 onward is my own work.

### 1. Loading and inspection

The CSV is read with pandas and inspected before anything is changed: shape (7,043 rows by 21 columns), data types, summary statistics and the number of distinct values per column. The inspection shows two things worth acting on. `customerID` has 7,043 distinct values, so it identifies rows and carries no signal. `TotalCharges` is text rather than a number.

### 2. Cleaning

- `customerID` is dropped.
- `Churn` is mapped to 0 (stayed) and 1 (churned): 5,174 and 1,869.
- 22 rows are identical once `customerID` is removed. They are kept. They are different customers on the same plan with the same values, and nothing in the dataset proves they are duplicates, so deleting them would delete real customers.
- `TotalCharges` is converted to a number. 11 values turn out to be blank, and all 11 belong to customers with `tenure = 0`, which means they are new customers who have not been billed a total yet. They are filled in later, after the split.
- Outliers are checked with the IQR rule on `tenure`, `MonthlyCharges` and `TotalCharges`. No value in any of the three columns falls outside its 1.5 x IQR fence, so no rows are removed.

### 3. Split before any fitting

The data is split 80/20 with `train_test_split(test_size=0.2, stratify=y, random_state=42)`: 5,634 rows for training and 1,409 for testing, with a churn rate of 0.2654 on both sides. Stratifying keeps that rate identical in the two sets; without it, a random split can leave the test set with noticeably more or fewer churners than the training set, and the scores become noisy.

**Why the split comes before anything is fitted.** Every step after the split learns a value from the data: the median used to fill blanks, the list of categories the encoder creates, the mean and standard deviation used to scale, and the synthetic churners SMOTE adds. If those values are computed on all 7,043 rows, then the 1,409 test customers have already influenced how the model is prepared, and the test score no longer measures performance on customers the model has never seen. The score comes out too high, and there is no way to tell by how much. Computing each value on the training set only and applying it to the test set keeps the test customers out of the preparation completely. That is why the imputation, encoding, scaling and SMOTE steps all call `fit` on the training set, and only `transform` on the test set.

### 4. Missing values

The median `TotalCharges` of the training set, 1,398.12, fills the 11 blanks in both sets. The combined median over all 7,043 rows is a different number, and using it would be the leak described above.

### 5. One-hot encoding

The 15 categorical columns are encoded with `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")`, fitted on the training set and applied to both sets. `drop="first"` leaves out one category per column, since the remaining dummies already imply it. `handle_unknown="ignore"` means a category the encoder never saw produces zeros instead of an error, which matters when the model meets new data. The result is 26 dummy columns; with the 4 numeric columns the feature count is 30.

### 6. Scaling

`StandardScaler` is fitted on the training set and applied to both sets, on the three continuous columns only: `tenure`, `MonthlyCharges` and `TotalCharges`. The dummy columns stay at 0 and 1, because scaling them would remove their "present or absent" meaning. `SeniorCitizen` is already 0/1 and is left alone.

### 7. Class imbalance

SMOTE is applied to the training set only, with `random_state=42`. It generates synthetic churners until the two classes are equal: 4,139 stayed and 1,495 churned become 4,139 and 4,139, 8,278 rows. The test set is not resampled, so evaluation still happens against the real 26.5% churn rate.

### 8. Models

Seven single models are trained on the balanced training set, then two ensembles built from the three strongest families:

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
| Stacking | the same three models, with Logistic Regression as the meta-model and 5-fold internal cross-validation |

No hyperparameter tuning was done and the final models were not cross-validated. Each one is trained once on the training set and scored once on the hold-out set, with fixed random seeds, so the numbers below are reproducible by re-running the notebook.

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

- **The notebook ranks by ROC-AUC**, so soft voting comes first and the confusion matrix and classification report in the next section are for soft voting. On F1 the best model is Gradient Boosting (0.6253), and on accuracy it is Stacking (0.7786). Three different metrics, three different winners.
- **The top three are effectively tied.** Voting, Gradient Boosting and Logistic Regression sit within 0.006 ROC-AUC of each other, and within 0.015 of the fourth. A gap that small on 1,409 test rows is not a real difference between models.
- **The ensembles did not earn their complexity.** Soft voting beats the best single model by 0.0019 ROC-AUC and loses to it on F1 (0.6148 against 0.6253). Stacking is worse than plain Gradient Boosting on both ROC-AUC and F1. On this dataset and this feature set, combining models added nothing.
- **Logistic Regression is a strong baseline.** It has the second-highest recall (0.7861) with none of the ensemble machinery, which matters if catching churners is the priority.
- **Gaussian Naive Bayes catches the most churners and is the least precise.** Recall 0.8663 means it finds 87% of them; precision 0.4314 means more than half of the customers it flags would have stayed. That is a heavy cost for a retention team.
- **Decision Tree is the weakest model** at 0.6786 ROC-AUC, which is expected from an unpruned tree on this data.

## Reading the confusion matrix

The notebook plots a confusion matrix for soft voting, the top model by ROC-AUC. Rows are what actually happened; columns are what the model predicted.

|  | Predicted stayed | Predicted churned |
| --- | --- | --- |
| **Actually stayed** (1,035) | 812 | 223 |
| **Actually churned** (374) | 109 | 265 |

- **812 true negatives**: customers who stayed and were left alone. Correct.
- **223 false positives**: customers who would have stayed but were flagged as churn risks. The cost is a retention offer spent on someone who was not leaving.
- **109 false negatives**: customers who churned and were not flagged. The cost is a customer lost with no attempt to keep them, which is usually the more expensive mistake.
- **265 true positives**: churners who were flagged and could be acted on.

From these four numbers: the model catches 265 of the 374 customers who actually churned, a recall of 70.9%, and of the 488 customers it flags, 265 really do churn, a precision of 54.3%. Overall it gets 1,077 of 1,409 customers right, an accuracy of 76.4%. The accuracy figure looks modest next to the 73.5% a "nobody churns" rule would score, but that rule catches zero churners. This model catches 265.

## What I would do next

- **Add cross-validation with SMOTE inside each fold.** Resampling before cross-validation inflates the scores, because synthetic copies of the same customer can land in both the training and validation folds. Wrapping the sampler in an imblearn pipeline keeps it inside each fold, and would give a more reliable estimate than a single hold-out split.
- **Tune the two strongest models.** A grid search over Gradient Boosting and Random Forest depth, learning rate and tree count is the obvious next step, and would probably move the result more than any further ensembling.
- **Compare SMOTE against class weights and threshold tuning.** `class_weight="balanced"` avoids synthetic data entirely, and the 0.5 decision threshold is arbitrary: at a 26.5% base rate, lowering it trades precision for recall, which is the right trade if a missed churner costs more than a wasted offer.
- **Look at what drives the predictions.** Permutation importance or the gradient boosting feature importances would show whether contract type, tenure and payment method come out on top as expected, and whether anything surprising is doing the work.
- **Calibrate the probabilities** with `CalibratedClassifierCV` if the output is going to be used as a risk score rather than a yes/no decision.
- **Turn the notebook into a pipeline.** A `ColumnTransformer` plus `Pipeline` would make preprocessing and model a single object that can be saved with joblib and applied to new customers without re-running cells in order.
- **Replace `SVC(probability=True)`**, which is deprecated in scikit-learn 1.9, with `CalibratedClassifierCV(SVC(), ensemble=False)`.

## How to run

1. Use Python 3.12 or newer. scikit-learn 1.10 requires it.
2. Install the dependencies: `pip install -r requirements.txt`
3. Download the CSV from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) or from [IBM's copy](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv). The data is not in this repository; `.gitignore` keeps CSV files out.
4. Put the CSV in the same folder as the notebook. The notebook reads it by name, `CSV_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"`, so nothing needs editing when the two sit together. To keep the CSV somewhere else, set `CSV_PATH` in the second code cell to its full path; on Windows use the `r"..."` prefix so the backslashes are not read as escape characters.
5. Run all cells from the top. The cells depend on each other, since later cells use variables such as `xtrain`, `xtest` and `ytest` built earlier, so restart the kernel and run all rather than running cells out of order.

## Files

| File | Contents |
| --- | --- |
| `telco_churn.ipynb` | The full analysis: inspection, cleaning, split, preprocessing, balancing, nine models, evaluation |
| `requirements.txt` | Pinned versions of the libraries the notebook was run with |
| `README.md` | This file |
| `.gitignore` | Keeps data files, virtual environments and model artefacts out of the repository |
