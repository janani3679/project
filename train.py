import pandas as pd

# Load dataset
df = pd.read_csv("data/schemes - Sheet1 - schemes - Sheet1 - schemes - Sheet1 - schemes - Sheet1.csv")

# Remove completely empty rows
df = df.dropna(how="all")


print("Empty rows removed successfully!")
print("New Shape:", df.shape)
print(df.shape)
print(df.isnull().sum())


print(df[df["scheme_name"].isnull()])
print(df[df["scheme_category"].isnull()])
# Fill missing values
df["state"] = df["state"].fillna("Any")
df["gender"] = df["gender"].fillna("Any")
df["category"] = df["category"].fillna("Any")
df["education_level"] = df["education_level"].fillna("Any")
df["occupation"] = df["occupation"].fillna("Any")

# Remove rows only if target column is missing
df = df.dropna(subset=["scheme_name"])

print(df.isnull().sum())
state_map = {
    "TN":"Tamil Nadu",
    "KA":"Karnataka",
    "KL":"Kerala",
    "AP":"Andhra Pradesh",
    "TS":"Telangana",
    "MH":"Maharashtra"
}

df["state"] = df["state"].replace(state_map)

df["education_level"] = df["education_level"].replace({
    "UG":"Undergraduate"
})
df["state"] = df["state"].replace({
    "India": "Any"
})
print("States:", df["state"].unique())
print("Categories:", df["category"].unique())
print("Education:", df["education_level"].unique())
from sklearn.model_selection import train_test_split
from sklearn.ensemble import  RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder




x = df[
    [
        "state",
        "gender",
        "category",
        "education_level",
        "scheme_category",
        "occupation",
        "min_age",
        "max_income"
    ]
]
y = df["scheme_name"]
categorical_cols = [
    "state",
    "gender",
    "category",
    "education_level",
    "scheme_category",
    "occupation"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    x[col] = le.fit_transform(x[col])
    encoders[col] = le
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)
model=RandomForestClassifier(n_estimators=100,criterion='entropy',random_state=42)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("prediction",y_pred)
print("actual",list(y_test))
print("accuracy:",accuracy_score(y_test,y_pred))
print("confusion matrix:\n",confusion_matrix(y_test,y_pred))
print("classification_report",classification_report(y_test,y_pred))
import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/scheme_model.pkl")
joblib.dump(encoders, "models/encoders.pkl")
joblib.dump(x.columns.tolist(), "models/columns.pkl")

