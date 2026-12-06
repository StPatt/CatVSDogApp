from flask import Flask, request, jsonify, render_template
from pathlib import Path
from PIL import Image, UnidentifiedImageError, ImageOps
from io import BytesIO
import tensorflow as tf
import numpy as np
import warnings

app = Flask(__name__)

# Limit the total request size.
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024

MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
ALLOWED_FORMATS = {"JPEG", "PNG"}

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# Load the trained model.
MODEL_PATH = Path(__file__).resolve().parent / "cat_dog_model.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

IMG_SIZE = (128, 128)

# Display the web client.
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# Handle oversized requests.
@app.errorhandler(413)
def request_too_large(error):
    return jsonify({
        "error": "Image upload is too large."
    }), 413


# Receive and classify an image.
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image was provided."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No file was selected."
        }), 400

    image_data = file.read(MAX_FILE_SIZE + 1)

    if len(image_data) == 0:
        return jsonify({
            "error": "The uploaded file is empty."
        }), 400

    if len(image_data) > MAX_FILE_SIZE:
        return jsonify({
            "error": "Image exceeds the 5 MB limit."
        }), 413

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            # Open and validate the image.
            with Image.open(BytesIO(image_data)) as image:

                if image.format not in ALLOWED_FORMATS:
                    return jsonify({
                        "error": "Only JPEG and PNG images are supported."
                    }), 415

                width, height = image.size

                if width < 32 or height < 32:
                    return jsonify({
                        "error": "Image dimensions are too small."
                    }), 400

                if width * height > MAX_PIXELS:
                    return jsonify({
                        "error": "Image dimensions are too large."
                    }), 400

                image.verify()

            # Reopen after verifying the image.
            with Image.open(BytesIO(image_data)) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")

                image = image.resize(
                    IMG_SIZE,
                    Image.Resampling.BILINEAR
                )

                image_array = np.array(
                    image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):
        return jsonify({
            "error": "Invalid or corrupted image file."
        }), 400

    try:
        # Send the image to the CNN.
        prediction = model.predict(
            image_array,
            verbose=0
        )

        score = float(prediction[0][0])

        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid prediction score")

        # Convert the numerical prediction into a label.
        if score >= 0.5:
            label = "Dog"
            confidence = score * 100
        else:
            label = "Cat"
            confidence = (1 - score) * 100

        return jsonify({
            "label": label,
            "confidence": round(confidence, 2)
        }), 200

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "The server could not classify the image."
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)