from flask import Flask, render_template, request
import numpy as np
import joblib

app= Flask(__name__)

#load model
model = joblib.load('penguin_rf_model.pkl')
encoder=joblib.load('species_encoder.pkl')

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data
    bill_length = float(request.form["bill-length"])
    bill_width = float(request.form["bill-width"])
    flipper_length = float(request.form["flipper-length"])
    body_mass = float(request.form["body-mass"])
    sex = int(request.form["sex"])
    island = int(request.form["island"])

    # Make prediction
    features = np.array([[bill_length, bill_width, flipper_length, body_mass, sex, island]])
    prediction = model.predict(features)
    species = encoder.inverse_transform(prediction)

    return render_template("index.html", prediction=species[0])   


if __name__ == "__main__":
    app.run(debug=True)