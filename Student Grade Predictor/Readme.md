Student Marks Prediction – A Machine Learning Project

Overview

The goal of this project is to predict a student’s final exam score by
analyzing factors such as study habits, previous academic performance,
and socioeconomic background.

The dataset contains several features, including
previous_years_grade_pct, study_hours, parents_education, family_income,
total_family_members, and other relevant attributes.

This is a regression problem, where the model attempts to predict a
student’s exam score as accurately as possible. The target variable is
final_grade_pct, which represents the student’s final examination score.

Dataset

The project uses a publicly available dataset from Kaggle.

Dataset source:
https://www.kaggle.com/datasets/chaitanyajamble/grade-prediction-based-on-socioeconomic-factors

The primary objective is to predict students’ final scores as accurately
as possible.

Exploratory Data Analysis (EDA)

Before training any models, I explored the dataset to understand its
structure, quality, and feature distributions.

The analysis included:

-   Checking for missing values, duplicate records, and potentially
    invalid observations.
-   Examining numerical and categorical features and their
    distributions.
-   Visualizing feature distributions using histograms and boxplots.
-   Using Pandas operations such as skew() and groupby() to validate
    visual observations.
-   Investigating relationships between individual features and the
    target variable.
-   Using a correlation heatmap to examine relationships between
    numerical features.
-   Investigating multicollinearity using the variance_inflation_factor
    function from statsmodels.

Skewness and Outlier Analysis

Several numerical features, including school_distance, family_income,
study_hours, and attendance, showed varying degrees of right and left
skewness. The target variable also exhibited a skewed distribution.

After inspecting these features, I did not find any suspicious
observations or clear data-entry errors. Therefore, I retained all
observations without removing outliers.

Potential Data Leakage

I identified columns such as at_risk_flag and grade_level as potentially
problematic because they are directly related to, or derived from, the
target variable.

Including these features could introduce data leakage and lead to overly
optimistic model performance. Therefore, I excluded them from model
training.

Data Preprocessing

The preprocessing stage included:

-   Separating the features and target variable.
-   Splitting the dataset into training and testing sets.
-   Using ColumnTransformer and Pipeline together to prevent data
    leakage during preprocessing.
-   Excluding features identified as potentially unsuitable or likely to
    introduce data leakage.

Model Training and Comparison

I started with Linear Regression and its regularized variants, Ridge and
Lasso, as baseline models. I then experimented with other regression
algorithms before moving on to ensemble learning methods.

Initial Model Results

  Model                    R²    RMSE    MAE
  ------------------- ------- ------- ------
  Linear Regression     0.333    9.49   7.00
  Ridge                 0.333    9.49   7.00
  Lasso                 0.327    9.53   7.03
  Decision Tree         0.230   10.20   7.48

The results from Linear Regression made me re-examine the preprocessing
pipeline. An R² score of 0.33, along with an RMSE of 9.49 and an MAE of
7.00, indicated relatively weak predictive performance.

After inspecting the pipeline, I found no issues with the preprocessing
steps or the overall workflow.

Next, I experimented with regularized versions of Linear Regression,
namely Ridge and Lasso. Both performed similarly to the baseline model.
Despite introducing regularization penalties, neither managed to
outperform Linear Regression.

I also experimented with ensemble methods in an attempt to improve
predictive performance, but none produced meaningful improvements.

Ensemble Model Results

  Model                       R²    RMSE    MAE
  ---------------------- ------- ------- ------
  Random Forest            0.280    9.86   7.32
  HistGradientBoosting     0.308    9.67   7.14
  XGBoost                  0.229   10.20   7.63

At this point, even more advanced ensemble algorithms failed to
outperform a relatively simple linear model.

To investigate whether this performance was consistent across different
data splits, I implemented cross-validation using Linear Regression and
Random Forest.

Cross-validation also helped me understand how consistently the models
performed across different subsets of the training data.

Cross-Validation Results

  Model                 Mean R²   Standard Deviation
  ------------------- --------- --------------------
  Linear Regression       0.314                0.014
  Random Forest           0.270                0.013

Here, Linear Regression and Random Forest continued to perform within
approximately the same ranges observed during the initial experiments.

The relatively low standard deviations also indicated that both models
performed consistently across different folds, with Linear Regression
maintaining a clear advantage.

Hyperparameter Tuning

I used GridSearchCV to tune multiple models. However, the results
remained largely unchanged, and Linear Regression continued to provide
the best performance.

Decision Tree Parameters

    'model__max_depth': [2, 3, 4, 5, 6, 8, 10]

HistGradientBoostingRegressor Parameters

    {
        'model__learning_rate': [0.03, 0.05, 0.1],
        'model__max_leaf_nodes': [15, 31, 63],
        'model__min_samples_leaf': [20, 50, 100],
        'model__l2_regularization': [0.0, 1.0, 10.0]
    }

XGBoost Parameters

    {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
        "model__min_child_weight": [5, 15, 30],
        "model__subsample": [0.8, 1.0],
        "model__reg_lambda": [1.0, 10.0]
    }

Best Hyperparameters

Among all the experiments, the best hyperparameters came from
HistGradientBoostingRegressor.

    best_params = {
        'model__l2_regularization': 1.0,
        'model__learning_rate': 0.05,
        'model__max_leaf_nodes': 15,
        'model__min_samples_leaf': 20
    }

    best_5fold_cv = 0.3018111643637357

However, even after hyperparameter tuning, there was no meaningful
improvement in RMSE, MAE, or R².

Final Model Evaluation

After experimenting with multiple regression algorithms, ensemble
methods, and hyperparameter tuning, none of the models managed to
outperform Linear Regression.

This suggests that the available features may contain limited predictive
information about the target variable. In other words, the models might
be approaching the performance ceiling imposed by the dataset.

Therefore, I selected Linear Regression as the final model, as it
achieved the best overall predictive performance among the models I
experimented with.

Key Learnings

This project taught me several important lessons about machine learning.
Interestingly, I might not have learned some of these things if the
models had achieved high accuracy from the beginning.

It also helped me understand machine learning from a broader
perspective.

1. A low score doesn’t necessarily mean failure.

Every model I experimented with, from Linear Regression to XGBoost,
achieved an R² score between approximately 0.23 and 0.33.

When very different algorithms produce results within a similar range,
it suggests that the dataset itself may be limiting predictive
performance rather than the choice of algorithm.

In such situations, better features or more informative data may help
more than simply choosing a more advanced model.

2. My initial assumption about tree-based models was wrong.

I initially thought tree-based models would perform better because
students’ final scores depend on multiple factors.

However, even after tuning Decision Trees, Random Forest, and boosting
algorithms, Linear Regression remained the best-performing model.

This taught me that simple models should be used as baselines rather
than treated as an afterthought.

3. Similar performance from Ridge and Lasso doesn’t necessarily indicate
a linear relationship.

Ridge and Lasso performed almost identically to Linear Regression.

This suggests that regularization did not provide a meaningful benefit
in this particular experiment. However, it does not prove that the
underlying relationships are linear.

To investigate non-linear relationships, I would need to examine
residual plots and experiment with non-linear models.

4. A negative R² score means performing worse than predicting the
average.

My unrestricted Decision Tree achieved an R² score of -0.61, indicating
that it performed worse than a model that simply predicts the average
target value.

This was a sign of severe overfitting.

Limiting max_depth to 5 improved its performance, bringing the R² score
to approximately 0.23.

5. A baseline is necessary to understand model performance.

A model that always predicts the average student score produces an RMSE
of approximately 11.6.

My Linear Regression model achieved an RMSE of 9.49.

Although the improvement is not particularly large, it provides a more
meaningful perspective on the model’s predictive ability than looking at
R² alone.

6. A single train-test split wasn’t enough.

I implemented 5-fold cross-validation to check whether the model
performance was consistent across different data splits.

The results were:

-   Linear Regression: Mean R² = 0.314, Standard Deviation = 0.014
-   Random Forest: Mean R² = 0.270, Standard Deviation = 0.013

The results confirmed that Linear Regression consistently outperformed
Random Forest across the folds.

7. Every feature needs to be examined for potential data leakage.

I excluded at_risk_flag and grade_level because they were potentially
derived from or directly related to the target variable.

I also had doubts about scholarship_status, so I experimented with
removing it.

The model’s performance dropped slightly (approximately 0.01 in R²),
suggesting that the feature provided some predictive information.
However, this alone does not conclusively establish that the feature is
free from data leakage.

8. Pipelines help keep preprocessing honest.

Using Pipeline and ColumnTransformer ensured that imputation, scaling,
and encoding were fitted using training data only.

This also helped prevent data leakage during cross-validation because
preprocessing was performed independently within each training fold.

9. Model coefficients help identify influential features.

The coefficient analysis showed that previous_years_grade_pct had a much
stronger influence on predictions than the other features.

I also learned that one-hot-encoded categorical features should be
interpreted within their respective feature groups rather than directly
compared with numerical features.

10. Repeatedly using the test set can make performance estimates
optimistic.

I compared multiple models using the test set during experimentation.

This means that my final test-set performance may be slightly optimistic
because model selection was influenced by the test results.

Cross-validation provides a more appropriate estimate for model
comparison, while a completely untouched test set should ideally be
reserved for final evaluation.

Conclusion

Linear Regression outperformed the other models in this experiment.

The results suggest that when a dataset contains limited predictive
information about its target variable, different algorithms may converge
towards a similar performance range.

This project taught me that improving model performance is not always
about using more advanced algorithms. Sometimes, understanding the
dataset and its limitations is far more important.

Limitations

The dataset’s representativeness and suitability for real-world
predictions have not been established.

Therefore, the results should be treated as an educational machine
learning experiment rather than a reliable system for predicting actual
students’ examination scores.

How to Run

1.  Install Python (I used Python 3.13.5).

2.  Install the required libraries:

        pip install -r requirements.txt

3.  Download the dataset from the Kaggle link provided above.

4.  Place the downloaded CSV file in the appropriate directory alongside
    the notebook, ensuring that its filename matches the one used in the
    notebook.

5.  Open the notebook in Jupyter Notebook or VS Code and run all cells.

Tools and Technologies

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Statsmodels
-   Scikit-learn
-   XGBoost


## DECISION TREE
![Decision Tree Report](images\decison_tree.png)

## LINEAR REGRESSION
![Decision Tree Report](images\lr.png)

## TUNED DECISION TREE
![Decision Tree Report](images\tuned_dt.png)

## HGB
![HistGradientBoosting and XGB](images\HistGB.png)

## Cross Validation on HGB and XGB
![Target Feature](images\cross_val_report.png)

## Coefficients
![Stacking Classifier](images\coefs.png)