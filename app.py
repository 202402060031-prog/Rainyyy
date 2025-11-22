from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load saved model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return "ML Model API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # input from user
    data = np.array(data).reshape(1, -1)

    pred = model.predict(data)[0]
    return jsonify({'prediction': int(pred)})

if __name__ == "__main__":
    app.run(debug=True)
