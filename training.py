import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# baca dataset
data = pd.read_csv("diabetes.csv")


# pisah data
X = data.drop("Outcome", axis=1)

y = data["Outcome"]


# split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# scaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)


# model
model = LogisticRegression()

model.fit(X_train, y_train)


# simpan
joblib.dump(model, "model.pkl")

joblib.dump(scaler, "scaler.pkl")


print("MODEL BERHASIL DISIMPAN")