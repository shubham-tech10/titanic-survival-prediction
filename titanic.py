import pandas as pd

df = pd.read_csv("train.csv")

print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# Missing values fill karo

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Cabin mein bahut zyada missing hai, isliye drop kar dete hain
df.drop('Cabin', axis=1, inplace=True)

print("Missing values handled!")

# Unnecessary columns hatao
df.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

# Text columns ko numbers mein convert karo
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

print(df.head())

from sklearn.model_selection import train_test_split

# Features aur Target
X = df.drop('Survived', axis=1)
y = df['Survived']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data split successful!")

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Model trained successfully")

from sklearn.metrics import accuracy_score
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
