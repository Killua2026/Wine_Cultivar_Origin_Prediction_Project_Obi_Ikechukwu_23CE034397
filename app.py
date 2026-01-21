import numpy as np
from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

# Load the trained model pipeline
base_dir = os.path.abspath(os.path.dirname(__file__))
model_path = os.path.join(base_dir, 'model', 'wine_cultivar_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form in exact order of training
        features = [
            float(request.form['alcohol']),
            float(request.form['malic_acid']),
            float(request.form['magnesium']),
            float(request.form['flavanoids']),
            float(request.form['color_intensity']),
            float(request.form['proline'])
        ]

        # Convert to numpy array
        final_features = [np.array(features)]
        
        # Predict
        prediction = model.predict(final_features)
        
        # Map the numeric result (0, 1, 2) to readable names
        # Based on Sklearn documentation for Wine Dataset
        cultivar_map = {
            0: "Class 0 (Barolo)",
            1: "Class 1 (Grignolino)",
            2: "Class 2 (Barbera)"
        }
        
        result_name = cultivar_map.get(prediction[0], "Unknown")
        
        return render_template('index.html', prediction_text=f"Predicted Origin: {result_name}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)