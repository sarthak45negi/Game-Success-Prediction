from flask import Flask, render_template, request, jsonify

from src.pipeline.prediction_pipeline import (
    PredictionPipeline,
    CustomData
)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        print("Received Data")
        print(data)

        game_data = CustomData(
            release_date=data["release_date"],
            required_age=int(data["required_age"]),
            price=float(data["price"]),
            dlc_count=int(data["dlc_count"]),
            windows=bool(data["windows"]),
            mac=bool(data["mac"]),
            linux=bool(data["linux"]),
            achievements=int(data["achievements"]),
            supported_languages=",".join(data["supported_languages"]),
            full_audio_languages=",".join(data["full_audio_languages"]),
            developers=data["developers"],
            publishers=data["publishers"],
            categories=",".join(data["categories"]),
            genres=",".join(data["genres"])
        )

        pred_df = game_data.get_data_as_dataframe()

        print("\nBefore PredictionPipeline")

        pipeline = PredictionPipeline()

        print("After PredictionPipeline")

        prediction = pipeline.predict(pred_df)

        print("Prediction =", prediction)

        return jsonify({
            "prediction": str(prediction)
        })

    except Exception as e:

        import traceback
        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run()