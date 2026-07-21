# Medical Insurance Cost Prediction

**Name:**
Jayant Chaudhary
 
**Application No.:**
IN26011386
 
**University Registration No.:**
23BCE10085
 
**University:**
VIT Bhopal University
 
**Internship:**
Artificial Intelligence and Machine Learning Internship – Batch 2(B) - 6:00 PM - 8:00 PM

## Objective
To predict medical insurance charges of a person using Multiple Linear Regression based on features like age, sex, bmi, children, smoker and region.

## Dataset Link
https://www.kaggle.com/datasets/mirichoi0218/insurance

## Libraries Used
- pandas
- numpy
- matplotlib
- scikit-learn

## Methodology
1. Loaded the dataset and checked first 5 rows, shape and column info.
2. Identified numerical features (age, bmi, children), categorical features (sex, smoker, region) and the target variable (charges).
3. Checked for missing values (none found).
4. Encoded categorical columns (sex, smoker, region) using Label Encoding.
5. Split data into 80% train and 20% test (1070 training rows, 268 testing rows).
6. Trained a Multiple Linear Regression model on the training data.
7. Predicted charges on test data and evaluated using MAE, MSE and R2 score.
8. Plotted actual vs predicted charges scatter plot.

## Results
MAE: 4186.51
MSE: 33635210.43
R2 Score: 0.7833

Observations:
- Smoker feature has by far the biggest impact on charges, with a coefficient of about 23,647, much higher than any other feature.
- Charges increase with age and bmi, both have a positive coefficient.
- The R2 score of 0.78 means the model explains about 78% of the variation in charges, which is decent but not perfect, some predictions are still far off from actual values.

## Conclusion
We built a Multiple Linear Regression model to predict insurance charges using age, sex, bmi, children, smoker and region as features. Smoking status came out as by far the most important factor affecting charges, followed by bmi and age, while sex and region had a much smaller effect. The model achieved an R2 score of 0.78, meaning it explains most of the variation in charges but not all of it, along with an MAE of about 4186 and MSE of about 33.6 million. One limitation is that Linear Regression assumes a linear relationship between features and charges, but in real life factors like smoking combined with high bmi can increase charges in a non-linear way, which this model cannot fully capture. A more advanced model like polynomial regression or random forest could possibly give better results for this problem.# AIML-Internship-Assignment-1
