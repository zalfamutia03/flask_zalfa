from flask import Flask, render_template, request
import joblib
import numpy as np


app = Flask(__name__)


model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = [
        float(request.form["preg"]),
        float(request.form["glu"]),
        float(request.form["bp"]),
        float(request.form["skin"]),
        float(request.form["insulin"]),
        float(request.form["bmi"]),
        float(request.form["dpf"]),
        float(request.form["age"])
    ]


    data = np.array(data).reshape(1,-1)


    data = scaler.transform(data)


    hasil = model.predict(data)


    if hasil[0] == 1:
        result = "Positif Diabetes"
    else:
        result = "Tidak Diabetes"


    return render_template(
        "index.html",
        prediction=result
    )


if __name__ == "__main__":
    app.run(debug=True)