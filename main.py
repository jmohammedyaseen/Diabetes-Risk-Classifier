import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import seaborn as sns
import matplotlib.pyplot as plt

import joblib
 
data = pd.read_csv("data/diabetes.csv")

print("\n\n\n--------data info --------\n")

print(data)
print("\n")
print(data.shape)
print("\n")
data.info()
print("\n")
print(data.head())

print("\n\n--------MISSING VALUES --------\n")
print(data.isnull().sum())

print("\n\n--------MEDIAN VALUES---------")
print(data.median(numeric_only=True))

x =data.drop("Outcome",axis= 1)
y = data["Outcome"]

print(x.head())
print(y.head())

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size= 0.2,random_state=42,stratify=y)

print("\n--------DATASET SHAPES--------")

print("X_train:", x_train.shape)
print("X_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

imputer = SimpleImputer(strategy="median")

x_train = imputer.fit_transform(x_train)
x_test = imputer.transform(x_test)

print("\n\n --------AFTER IMPUTATION---------")

print("missing values in x_train :",pd.isna(x_train).sum())
print("missing values in x_test :",pd.isna(x_test).sum())


model = LogisticRegression(max_iter= 1000)

model.fit(x_train,y_train)

print("\n\n--------MODEL TRAINING COMPLETED--------\n\n")

y_pred = model.predict(x_test)
print("predited result :",y_pred)

print("actual result :",y_test)


 
accuracy = accuracy_score(y_test, y_pred)

print("\nACCURACY:", accuracy)
print("ACCURACY PERCENTAGE:", accuracy * 100, "%")


precision = precision_score(y_test, y_pred)

print("\nPRECISION:", precision)


recall = recall_score(y_test, y_pred)

print("\nRECALL:", recall)

 
f1 = f1_score(y_test, y_pred)

print("\nF1 SCORE:", f1)


cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

 
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))


plt.figure(figsize=(8,5))

sns.heatmap(
    cm,
    annot = True,
    fmt = "d",
    cmap = "Blues",
    xticklabels = ["NO DIABETES","DIABETES"],
    yticklabels = ["NO DIABETES","DIABETES"]
    )

plt.xlabel("PREDICTED RESULT")
plt.ylabel("ACTUAL RESULT")
plt.title("DIABETES PREDICTION CONFUSION MATRIX")
plt.tight_layout()
plt.show()

joblib.dump(model,"diabetes_model.pkl")
joblib.dump(imputer,"diabetes_imputer.pkl")
print("\nMODEL AND IMPUTER SAVED")

# NEW DATA AFTER LOADING MODEL AND IMPUTER



loaded_model = joblib.load("diabetes_model.pkl")
loaded_imputer = joblib.load("diabetes_imputer.pkl")

new_data = [[2,120,70,30,120,50,0.9,60]]

new_data = loaded_imputer.transform(new_data)
prediction = loaded_model.predict(new_data)

if prediction[0] == 1:
    print("DIABETES PATIENT")
else:
    print("NOT A DIABETES PATIENT")