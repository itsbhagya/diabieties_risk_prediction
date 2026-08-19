from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained LogisticRegression model
with open('LogisticRegression.pkl', 'rb') as f:
    model = pickle.load(f)

# Single HTML Template with CSS and JS included
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Health Risk Assessment Predictor</title>
    <!-- Canvas Confetti Library for Balloon / Celebration Effect -->
    <script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.6.0/dist/confetti.browser.min.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #f4f7f6;
            margin: 0;
            padding: 40px 20px;
            display: flex;
            justify-content: center;
        }
        .container {
            background-color: #ffffff;
            padding: 30px 40px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            max-width: 900px;
            width: 100%;
        }
        h2 {
            text-align: center;
            color: #1a1a1a;
            margin-bottom: 5px;
        }
        p.subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
        }
        label {
            font-size: 13px;
            font-weight: 600;
            color: #333;
            margin-bottom: 6px;
        }
        input {
            padding: 10px;
            border: 1px solid #ccc;
            border-radius: 4px;
            font-size: 14px;
        }
        .btn-container {
            grid-column: span 3;
            margin-top: 15px;
        }
        button {
            width: 100%;
            background-color: #2563eb;
            color: white;
            border: none;
            padding: 14px;
            font-size: 16px;
            font-weight: bold;
            border-radius: 6px;
            cursor: pointer;
            transition: background 0.2s;
        }
        button:hover {
            background-color: #1d4ed8;
        }
        #result {
            margin-top: 20px;
            text-align: center;
            font-size: 20px;
            font-weight: bold;
            color: #10b981;
        }
    </style>
</head>
<body>

<div class="container">
    <h2>Health Risk Assessment Predictor</h2>
    <p class="subtitle">Enter the personal and clinical metrics below to evaluate risk levels.</p>

    <form id="predictionForm" class="form-grid">
        <div class="form-group">
            <label>Age</label>
            <input type="number" name="age" required>
        </div>
        <div class="form-group">
            <label>Gender (0: Female, 1: Male)</label>
            <input type="number" name="gender" min="0" max="1" required>
        </div>
        <div class="form-group">
            <label>City Code</label>
            <input type="number" name="city_code" required>
        </div>

        <div class="form-group">
            <label>BMI</label>
            <input type="number" step="0.1" name="bmi" required>
        </div>
        <div class="form-group">
            <label>Family History Diabetes (0/1)</label>
            <input type="number" name="family_history" min="0" max="1" required>
        </div>
        <div class="form-group">
            <label>Physical Activity Level</label>
            <input type="number" name="activity_level" required>
        </div>

        <div class="form-group">
            <label>Diet Type</label>
            <input type="number" name="diet_type" required>
        </div>
        <div class="form-group">
            <label>Smoking Status (0/1)</label>
            <input type="number" name="smoking_status" min="0" max="1" required>
        </div>
        <div class="form-group">
            <label>Alcohol Consumption</label>
            <input type="number" name="alcohol_consumption" required>
        </div>

        <div class="form-group">
            <label>Hours Sleep / Night</label>
            <input type="number" step="0.1" name="sleep_hours" required>
        </div>
        <div class="form-group">
            <label>Stress Level</label>
            <input type="number" name="stress_level" required>
        </div>
        <div class="form-group">
            <label>Fasting Blood Sugar</label>
            <input type="number" step="0.1" name="fasting_blood_sugar" required>
        </div>

        <div class="form-group">
            <label>HbA1c Level</label>
            <input type="number" step="0.1" name="hba1c_level" required>
        </div>
        <div class="form-group">
            <label>BP Systolic</label>
            <input type="number" name="bp_systolic" required>
        </div>
        <div class="form-group">
            <label>BP Diastolic</label>
            <input type="number" name="bp_diastolic" required>
        </div>

        <div class="form-group">
            <label>Waist Circumference (Cm)</label>
            <input type="number" step="0.1" name="waist_circumference" required>
        </div>
        <div class="form-group">
            <label>Income Bracket</label>
            <input type="number" name="income_bracket" required>
        </div>

        <div class="btn-container">
            <button type="submit">Predict Assessment Level</button>
        </div>
    </form>

    <div id="result"></div>
</div>

<script>
    document.getElementById('predictionForm').addEventListener('submit', function(e) {
        e.preventDefault();
        
        const formData = new FormData(this);

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                document.getElementById('result').innerText = "Predicted Assessment Level: " + data.prediction;

                // Fire Balloon / Confetti Burst
                confetti({
                    particleCount: 150,
                    spread: 80,
                    origin: { y: 0.6 }
                });
            } else {
                document.getElementById('result').innerText = "Error: " + data.error;
            }
        })
        .catch(err => console.error(err));
    });
</script>

</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        
        # Extract features in exact model input sequence
        feature_values = [
            float(data.get('age', 0)),
            float(data.get('gender', 0)),
            float(data.get('city_code', 0)),
            float(data.get('bmi', 0)),
            float(data.get('family_history', 0)),
            float(data.get('activity_level', 0)),
            float(data.get('diet_type', 0)),
            float(data.get('smoking_status', 0)),
            float(data.get('alcohol_consumption', 0)),
            float(data.get('sleep_hours', 0)),
            float(data.get('stress_level', 0)),
            float(data.get('fasting_blood_sugar', 0)),
            float(data.get('hba1c_level', 0)),
            float(data.get('bp_systolic', 0)),
            float(data.get('bp_diastolic', 0)),
            float(data.get('waist_circumference', 0)),
            float(data.get('income_bracket', 0))
        ]
        
        input_data = np.array([feature_values])
        prediction = model.predict(input_data)[0]
        
        return jsonify({'success': True, 'prediction': str(prediction)})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
