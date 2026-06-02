from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from io import BytesIO
import numpy as np
import base64

app = Flask(__name__)

# Load trained model
model = load_model("model/pneumonia_model.h5")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]

    image_data = file.read()

    # Convert image for preview
    encoded_image = base64.b64encode(image_data).decode("utf-8")

    img_bytes = BytesIO(image_data)

    img = image.load_img(img_bytes, target_size=(150, 150))

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        result = "PNEUMONIA"
        confidence = float(prediction[0][0] * 100)
        result_class = "danger"
    else:
        result = "NORMAL"
        confidence = float((1 - prediction[0][0]) * 100)
        result_class = "success"

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence, 2),
        image_data=encoded_image,
        result_class=result_class
    )


if __name__ == "__main__":
    app.run(debug=True)