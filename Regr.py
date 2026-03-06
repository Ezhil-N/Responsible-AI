import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics


df = pd.read_csv('credit_data.csv')

protected_attribute = 'sex'
outcome = 'loan_status'

correlation = df.groupby([protected_attribute, 'zip_code']).size().unstack(fill_value=0)

print(correlation)

features = ['age', 'income', 'zip_code']
X = df[features]
y = df[outcome]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
