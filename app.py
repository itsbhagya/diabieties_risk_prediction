import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Model load karne ke liye
MODEL_PATH = "model.pkl"  # Apne pickle file ka naam check kar lein
model = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

# Rocket Theme UI HTML Template with CSS & JS Confetti Balloons
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Rocket ML Predictor 🚀</title>
    <!-- Canvas Confetti Library for Balloons/Confetti Effect -->
    <script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.6.0/dist/confetti.browser.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }

        body {
            background: linear-gradient(135deg, #0b0d1b 0%, #1a1c3b 50%, #080321 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            color: #ffffff;
            overflow-x: hidden;
            position: relative;
        }

        /* Animated Stars Background */
        body::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: radial-gradient(2px 2px at 20px 30px, #eee, rgba(0,0,0,0)),
                        radial-gradient(2px 2px at 40px 70px, #fff, rgba(0,0,0,0)),
                        radial-gradient(1px 1px at 90px 40px, #fff, rgba(0,0,0,0));
            background-repeat: repeat;
            background-size: 200px 200px;
            opacity: 0.3;
            z-index: 1;
        }

        .container {
            position: relative;
            z-index: 2;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 20px;
            padding: 40px;
            width: 90%;
            max-width: 480px;
            box-shadow: 0 15px 35px rgba(0, 0, 0, 0.6), 0 0 30px rgba(255, 75, 43, 0.2);
            text-align: center;
        }

        .rocket-icon {
            font-size: 55px;
            animation: float 3s ease-in-out infinite;
            display: inline-block;
            margin-bottom: 10px;
        }

        @keyframes float {
            0%, 100% { transform: translateY(0px) rotate(0deg); }
            50% { transform: translateY(-12px) rotate(5deg); }
        }

        h1 {
            font-size: 26px;
            margin-bottom: 8px;
            background: linear-gradient(45deg, #ff416c, #ff4b2b, #ffb347);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
        }

        p.subtitle {
            font-size: 13px;
            color: #a0a5c3;
            margin-bottom: 25px;
        }

        .input-group {
            margin-bottom: 20px;
            text-align: left;
        }

        label {
            display: block;
            font-size: 13px;
            color: #d1d5db;
            margin-bottom: 6px;
            font-weight: 500;
        }

        input[type="text"], input[type="number"] {
            width: 100%;
            padding: 12px 16px;
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            color: #fff;
            font-size: 14px;
            outline: none;
            transition: all 0.3s ease;
        }

        input:focus {
            border-color: #ff4b2b;
            box-shadow: 0 0 10px rgba(255, 75, 43, 0.4);
        }

        .btn-submit {
            width: 100%;
            padding: 14px;
            border: none;
            border-radius: 10px;
            background: linear-gradient(45deg, #ff416c, #ff4b2b);
            color: white;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            margin-top: 10px;
            letter-spacing: 1px;
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(255, 75, 43, 0.5);
        }

        .btn-submit:active {
            transform: translateY(0);
        }

        .result-box {
            margin-top: 25px;
            padding: 15px;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            font-size: 18px;
            font-weight: 600;
            color: #00ffcc;
            text-shadow: 0 0 8px rgba(0, 255, 204, 0.4);
            animation: fadeIn 0.5s ease-in;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: scale(0.95); }
            to { opacity: 1; transform: scale(1); }
        }
    </style>
</head>
<body>

    <div class="container">
        <div class="rocket-icon">🚀</div>
        <h1>Rocket Predictor</h1>
        <p class="subtitle">Logistic Regression Machine Learning Model</p>

        <form action="/predict" method="POST">
            <div class="input-group">
                <label for="features">Input Features (Comma Separated Values):</label>
                <input type="text" id="features" name="features" placeholder="e.g. 1.2, 3.4, 0.5" required value="{{ user_input if user_input else '' }}">
            </div>

            <button type="submit" class="btn-submit">LAUNCH PREDICTION 🎯</button>
        </form>

        {% if prediction_text %}
            <div class="result-box">
                {{ prediction_text }}
            </div>
            <script>
                // Prediction trigger hote hi Balloons/Confetti Burst hoga
                window.onload = function() {
                    var count = 200;
                    var defaults = { origin: { y: 0.7 } };

                    function fire(particleRatio, opts) {
                      confetti(Object.assign({}, defaults, opts, {
                        particleCount: Math.floor(count * particleRatio)
                      }));
                    }

                    fire(0.25, { spread: 26, startVelocity: 55, colors: ['#ff416c', '#ff4b2b'] });
                    fire(0.2, { spread: 60, colors: ['#ffffff', '#00ffcc'] });
                    fire(0.35, { spread: 100, decay: 0.91, scalar: 0.8 });
                    fire(0.1, { spread: 120, startVelocity: 25, decay: 0.92, colors: ['#ffb347', '#ff416c'] });
                    fire(0.1, { spread: 120, startVelocity: 45 });
                };
            </script>
        {% endif %}
    </div>

</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template_string(HTML_TEMPLATE, prediction_text="Error: Model file (model.pkl) not found!")

    try:
        raw_input = request.form["features"]
        # Input features ko parse karein
        input_data = [float(x.strip()) for x in raw_input.split(",")]
        final_features = [np.array(input_data)]
        
        prediction = model.predict(final_features)
        output = prediction[0]

        return render_template_string(
            HTML_TEMPLATE, 
            prediction_text=f"Prediction Result: {output}",
            user_input=raw_input
        )
    except Exception as e:
        return render_template_string(
            HTML_TEMPLATE, 
            prediction_text=f"Invalid Input! Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
