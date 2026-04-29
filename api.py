from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load the trained ML model
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_news_model.pkl")
pipeline = joblib.load(MODEL_PATH)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text", "")
    
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400
    
    probs = pipeline.predict_proba([text])[0]
    pred_idx = pipeline.predict([text])[0]
    
    if pred_idx == 1:
        prediction = "REAL"
        confidence = float(probs[1])
    else:
        prediction = "FAKE"
        confidence = float(probs[0])
    
    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
    })

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": pipeline is not None})

if __name__ == "__main__":
    app.run(port=5050, debug=True, use_reloader=False)
