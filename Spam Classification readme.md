Spam Classification using Naïve Bayes and AdaBoost
Overview

This project aims to classify text messages as Spam or Ham (Not Spam) using machine learning.
Two models are implemented and compared:

Multinomial Naïve Bayes

AdaBoost (with Decision Tree base learners)


The workflow includes dataset creation, text preprocessing, feature extraction using TF-IDF, model training, and evaluation.

Dataset

A small labeled dataset of text messages was used.
Format:

text	label

'Win cash now'                      :spam
'see you at the exam'               :ham
'happy birthday!'                   :ham
'your account has earned rewards'   :spam
'Thanks for the help'               :ham

Labels:

spam = Unwanted / promotional / scam message

ham = Normal message


Machine Learning Pipeline

 Preprocessing

Lowercasing

Removing punctuation

Stopword removal

Tokenization

Vectorization using TF-IDF


TF-IDF helps the model understand which words are important compared to how often they appear.

Example:

Words like free, claim, win, offer → high spam probability

Words like meeting, friend, tomorrow → usually ham

 Models Used

 1. Multinomial Naïve Bayes

A probabilistic model based on Bayes’ Theorem.

Works very well with text and bag-of-words data

Fast and low memory usage

Approximates word independence


 2. AdaBoost (Adaptive Boosting)

An ensemble method.

Trains multiple weak learners (decision stumps)

Each iteration focuses on misclassified samples

Produces a weighted final prediction


Implementation

Core libraries used:

pandas
scikit-learn
numpy

Steps:

1. Load dataset
2. Train-test split (80:20)
3. Transform text → TF-IDF vectors
4. Train Naïve Bayes & AdaBoost
5. Evaluate performance

Performance Comparison: Naïve Bayes vs AdaBoost

Metric	Naïve Bayes	AdaBoost

Accuracy	Higher (Typically)	Moderate–Good
Speed	Very fast	Slow
Spam Recall	High	Medium
Dataset Size Sensitivity	Low	High
Works best on	Text (sparse)	Numeric/tabular


Why Naïve Bayes performs better

Text data → high dimensional + sparse

Spam detection is keyword-driven

NB learns word-level probability distributions effectively

OUTPUT:
Naive Bayes Accuracy: 1.0
              precision    recall  f1-score   support

         ham       1.00      1.00      1.00         1

    accuracy                           1.00         1
   macro avg       1.00      1.00      1.00         1
weighted avg       1.00      1.00      1.00         1

AdaBoost Accuracy: 1.0
              precision    recall  f1-score   support

         ham       1.00      1.00      1.00         1

    accuracy                           1.00         1
   macro avg       1.00      1.00      1.00         1
weighted avg       1.00      1.00      1.00         1