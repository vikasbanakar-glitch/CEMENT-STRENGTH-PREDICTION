from flask import Flask, render_template, jsonify, request, send_file
from src.exception import CustomException
from src.logger import logging as lg
import os, sys
import pandas as pd

from src.pipeline.train_pipeline import TrainPipeline
from src.pipeline.predict_pipeline import PredictionPipeline

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/train")
def train_route():
    try:
        train_pipeline = TrainPipeline()
        train_pipeline.run_pipeline()

        return jsonify({"message": "Training Successful"})

    except Exception as e:
        raise CustomException(e, sys)


# ==================================================
#                PREDICT FORM / JSON
# ==================================================
@app.route("/predict", methods=["POST", "GET"])
def predict():
    try:
        # GET Route
        if request.method == "GET":
            return jsonify({
                "message": "Predict endpoint is working. Use POST to submit data."
            })

        # POST Route
        if request.method == "POST":
            form_data = dict(request.form)
            lg.info(f"Received prediction data: {form_data}")

            # Convert form data → dataframe
            df = pd.DataFrame([form_data])

            # Create pipeline WITHOUT file upload
            prediction_pipeline = PredictionPipeline(request=None)

            preds = prediction_pipeline.predict(df)

            return jsonify({
                "status": "success",
                "prediction": str(preds[0])
            })

    except Exception as e:
        raise CustomException(e, sys)


# ==================================================
#           FILE UPLOAD → CSV PREDICTION
# ==================================================
@app.route("/upload", methods=["POST", "GET"])
def upload():
    try:
        if request.method == "POST":
            prediction_pipeline = PredictionPipeline(request)
            prediction_file_detail = prediction_pipeline.run_pipeline()

            lg.info("Prediction completed. Downloading prediction file.")

            return send_file(
                prediction_file_detail.prediction_file_path,
                download_name=prediction_file_detail.prediction_file_name,
                as_attachment=True
            )

        # GET Route → open upload page
        return render_template("upload_file.html")

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
