from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# ===============================
# Load pipeline
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "titanic_pipeline.joblib")

pipeline = joblib.load(MODEL_PATH)

# ===============================
# Home Page
# ===============================
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None
    explanation = []

    if request.method == "POST":
        data = {
            "Pclass": int(request.form["Pclass"]),
            "Age": float(request.form["Age"]),
            "SibSp": int(request.form["SibSp"]),
            "Parch": int(request.form["Parch"]),
            "Fare": float(request.form["Fare"]),
            "Sex": request.form["Sex"],
            "Embarked": request.form["Embarked"]
        }

        X = pd.DataFrame([data])

        prediction = int(pipeline.predict(X)[0])
        probability = round(float(pipeline.predict_proba(X)[0][1]), 3)

        # ===== Explanation Logic =====
        if data["Sex"] == "female":
            explanation.append("Female passengers had higher survival rates.")
        else:
            explanation.append("Male passengers had lower survival rates.")

        if data["Pclass"] == 1:
            explanation.append("First class passengers were prioritized.")
        elif data["Pclass"] == 3:
            explanation.append("Third class passengers had lower survival chances.")

        if data["Age"] < 12:
            explanation.append("Children had higher priority during evacuation.")

        if data["Fare"] > 50:
            explanation.append("Higher ticket fares were associated with better survival chances.")

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        explanation=explanation
    )

# ===============================
# API Endpoint
# ===============================
@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json()

    X = pd.DataFrame([{
        "Pclass": data["Pclass"],
        "Age": data["Age"],
        "SibSp": data["SibSp"],
        "Parch": data["Parch"],
        "Fare": data["Fare"],
        "Sex": data["Sex"],
        "Embarked": data["Embarked"]
    }])

    pred = int(pipeline.predict(X)[0])
    prob = float(pipeline.predict_proba(X)[0][1])

    return jsonify({
        "prediction": pred,
        "probability": round(prob, 3),
        "result": "Survived" if pred == 1 else "Did Not Survive"
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860,debug=True)
