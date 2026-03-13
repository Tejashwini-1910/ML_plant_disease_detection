from flask import Flask, render_template, request
import os
from predict import predict_disease

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    filename = file.filename
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    result = predict_disease(filepath)

    return render_template(
        "index.html",
        prediction=result,
        image_path="uploads/" + filename
    )


if __name__ == "__main__":
    app.run(debug=True)