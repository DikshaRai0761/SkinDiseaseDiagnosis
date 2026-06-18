from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
from werkzeug.utils import secure_filename
from datetime import datetime
import numpy as np
import os

app = Flask(__name__)

# Upload Folder
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Model
model = load_model("model/mobilenet_skin_model.keras")

# Class Names
class_names = [
    "Eczema",
    "Warts & Viral Infection",
    "Melanoma",
    "Atopic Dermatitis",
    "Basal Cell Carcinoma",
    "Melanocytic Nevi",
    "Benign Keratosis",
    "Psoriasis",
    "Seborrheic Keratoses",
    "Tinea Ringworm"
]

# Disease Information
disease_info = {
    "Eczema": {
        "description": "A skin condition that causes dry, itchy and inflamed skin.",
        "symptoms": "Itching, redness, dry skin, rashes",
        "precautions": "Use moisturizers and avoid harsh soaps."
    },

    "Warts & Viral Infection": {
        "description": "Skin infection caused by viruses.",
        "symptoms": "Small rough growths on skin",
        "precautions": "Avoid direct contact and maintain hygiene."
    },

    "Melanoma": {
        "description": "A serious type of skin cancer.",
        "symptoms": "Unusual moles, color changes, bleeding",
        "precautions": "Consult a dermatologist immediately."
    },

    "Atopic Dermatitis": {
        "description": "Chronic inflammatory skin disease.",
        "symptoms": "Dry skin, itching, rashes",
        "precautions": "Keep skin moisturized."
    },

    "Basal Cell Carcinoma": {
        "description": "Most common type of skin cancer.",
        "symptoms": "Pearly bumps, non-healing sores",
        "precautions": "Seek medical advice."
    },

    "Melanocytic Nevi": {
        "description": "Common skin moles.",
        "symptoms": "Brown or black spots",
        "precautions": "Monitor for changes."
    },

    "Benign Keratosis": {
        "description": "Usually harmless skin growths.",
        "symptoms": "Waxy or rough skin lesions",
        "precautions": "Consult doctor if growth changes."
    },

    "Psoriasis": {
        "description": "Autoimmune skin disease.",
        "symptoms": "Scaly patches, itching",
        "precautions": "Avoid skin injury and stress."
    },

    "Seborrheic Keratoses": {
        "description": "Non-cancerous skin growths.",
        "symptoms": "Brown, black or tan growths",
        "precautions": "Usually harmless."
    },

    "Tinea Ringworm": {
        "description": "Fungal skin infection.",
        "symptoms": "Circular itchy rash",
        "precautions": "Keep skin clean and dry."
    }
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No file selected"

    try:

        # Save uploaded image
        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        # Load image
        img = Image.open(filepath).convert("RGB")

        img = img.resize((224, 224))

        img_array = np.array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # Prediction
        prediction = model.predict(
            img_array,
            verbose=0
        )

        predicted_index = np.argmax(prediction)

        predicted_class = class_names[
            predicted_index
        ]

        confidence = round(
            float(np.max(prediction)) * 100,
            2
        )

        # Confidence Level
        if confidence >= 80:
            risk_level = "High Confidence"
        elif confidence >= 60:
            risk_level = "Moderate Confidence"
        else:
            risk_level = "Low Confidence"

        # Prediction Time
        prediction_time = datetime.now().strftime(
            "%d %B %Y, %I:%M %p"
        )

        # Top 3 Predictions
        top3_idx = np.argsort(
            prediction[0]
        )[-3:][::-1]

        top_predictions = []

        for idx in top3_idx:

            top_predictions.append({
                "disease": class_names[idx],
                "confidence": round(
                    float(prediction[0][idx]) * 100,
                    2
                )
            })

        info = disease_info.get(
            predicted_class,
            {}
        )

        return render_template(
            "result.html",
            disease=predicted_class,
            confidence=confidence,
            risk_level=risk_level,
            prediction_time=prediction_time,
            description=info.get(
                "description",
                ""
            ),
            symptoms=info.get(
                "symptoms",
                ""
            ),
            precautions=info.get(
                "precautions",
                ""
            ),
            top_predictions=top_predictions,
            image_path=filepath
        )

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)