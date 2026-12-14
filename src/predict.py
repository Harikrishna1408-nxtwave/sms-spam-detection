import joblib
from pathlib import Path


# Find project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Define model location
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"


# Load trained model
model = joblib.load(MODEL_PATH)


def predict_message(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    classes = model.classes_

    confidence = probabilities[list(classes).index(prediction)]

    return {
        "message": message,
        "prediction": prediction,
        "confidence": round(float(confidence) * 100, 2)
    }


# Test prediction
if __name__ == "__main__":

    sample_message = "Hey, are you coming to college tomorrow?"

    result = predict_message(sample_message)

    print("Message:", result["message"])
    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")