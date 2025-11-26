import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
data = pd.DataFrame({
    'text': ['Win cash now', 'see you at the exam', 'happy birthday!', 'your account has earned rewards', 'Thanks for the help'],
    'label': ['spam', 'ham', 'ham', 'spam', 'ham']
})
data.head()
# 6. Preprocessing
X = data['text']
y = data['label']
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
# 7. Train Naive Bayes Classifier
nb = MultinomialNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
print('Naive Bayes Accuracy:', accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))
# 8. Train AdaBoost Classifier
weak_learner = DecisionTreeClassifier(max_depth=1)
ada = AdaBoostClassifier(estimator=weak_learner, n_estimators=50)
ada.fit(X_train, y_train)
y_pred_ada = ada.predict(X_test)
print('AdaBoost Accuracy:', accuracy_score(y_test, y_pred_ada))
print(classification_report(y_test, y_pred_ada))