import flask
from flask import Flask, request, jsonify, render_template, abort
import numpy as np
import pickle
import pandas as pd
import os
import traceback # For detailed error logging

app = Flask(__name__)

# --- Configuration ---
CLINICAL_MODEL_FILENAME = 'dry_eye_model.pkl'
METABOLOMICS_MODEL_FILENAME = 'metabolomics_model.pkl'

# --- Global Variables for Loaded Artifacts ---
clinical_artifacts = None
metabolomics_artifacts = None
clinical_model_status = "Not loaded"
metabolomics_model_status = "Not loaded"

# --- Load Models and Artifacts ---
def load_artifacts():
    """Loads model bundles at startup and sets status."""
    global clinical_artifacts, metabolomics_artifacts, clinical_model_status, metabolomics_model_status
    print("Attempting to load model artifacts...") # Log start

    # --- Load Clinical Model Bundle ---
    try:
        if os.path.exists(CLINICAL_MODEL_FILENAME):
            with open(CLINICAL_MODEL_FILENAME, 'rb') as f:
                clinical_artifacts = pickle.load(f)
            print(f"✓ Clinical model bundle ('{CLINICAL_MODEL_FILENAME}') loaded successfully.")

            # Validate bundle structure
            required_keys = ['model', 'preprocessed_columns'] # Scaler is optional
            if not isinstance(clinical_artifacts, dict) or not all(key in clinical_artifacts for key in required_keys):
                print(f"❌ ERROR: Clinical bundle '{CLINICAL_MODEL_FILENAME}' has invalid structure. Missing keys or not a dict. Keys found: {list(clinical_artifacts.keys()) if isinstance(clinical_artifacts, dict) else 'Not a dict'}")
                clinical_model_status = f"Error: Invalid bundle structure in {CLINICAL_MODEL_FILENAME}"
                clinical_artifacts = None # Invalidate if structure is wrong
            else:
                model_name = type(clinical_artifacts['model']).__name__
                scaler_obj = clinical_artifacts.get('scaler') # Get the scaler object or None
                scaler_status = f"Scaler: {type(scaler_obj).__name__}" if scaler_obj else "No Scaler"
                num_cols = len(clinical_artifacts.get('preprocessed_columns', []))
                clinical_model_status = f"Ready: {model_name} ({scaler_status}, {num_cols} features)" # Changed "Loaded" to "Ready"
                print(f"  - Model: {model_name}")
                print(f"  - {scaler_status}")
                print(f"  - Expected columns ({num_cols}): {clinical_artifacts.get('preprocessed_columns', [])[:5]}...")
        else:
            print(f"❌ ERROR: Clinical model file '{CLINICAL_MODEL_FILENAME}' not found.")
            clinical_model_status = f"Error: File '{CLINICAL_MODEL_FILENAME}' not found."
            clinical_artifacts = None
    except Exception as e:
        print(f"❌ ERROR loading clinical model bundle: {e}")
        traceback.print_exc()
        clinical_model_status = f"Error loading {CLINICAL_MODEL_FILENAME}: Check logs" # More generic error for UI
        clinical_artifacts = None

    # --- Load Metabolomics Model Bundle ---
    try:
        if os.path.exists(METABOLOMICS_MODEL_FILENAME):
            with open(METABOLOMICS_MODEL_FILENAME, 'rb') as f:
                metabolomics_artifacts = pickle.load(f)
            print(f"✓ Metabolomics model bundle ('{METABOLOMICS_MODEL_FILENAME}') loaded successfully.")

            # Define expected keys (adjust feature key if notebook used different name)
            # Use 'selected_features' if present, otherwise default to 'preprocessed_columns'
            feature_key = 'selected_features' if 'selected_features' in metabolomics_artifacts else 'preprocessed_columns'
            required_keys = ['model', 'scaler', feature_key]

            if not isinstance(metabolomics_artifacts, dict) or not all(key in metabolomics_artifacts for key in required_keys):
                print(f"❌ ERROR: Metabolomics bundle '{METABOLOMICS_MODEL_FILENAME}' has invalid structure. Missing keys or not a dict. Keys found: {list(metabolomics_artifacts.keys()) if isinstance(metabolomics_artifacts, dict) else 'Not a dict'}")
                metabolomics_model_status = f"Error: Invalid bundle structure in {METABOLOMICS_MODEL_FILENAME}"
                metabolomics_artifacts = None
            elif metabolomics_artifacts.get('scaler') is None:
                # Scaler is MANDATORY for this model based on notebook
                print(f"❌ ERROR: Metabolomics bundle '{METABOLOMICS_MODEL_FILENAME}' is missing the required scaler!")
                metabolomics_model_status = f"Error: Scaler missing in {METABOLOMICS_MODEL_FILENAME}"
                metabolomics_artifacts = None
            else:
                model_name = type(metabolomics_artifacts['model']).__name__
                scaler_name = type(metabolomics_artifacts['scaler']).__name__
                num_features = len(metabolomics_artifacts.get(feature_key, []))
                metabolomics_model_status = f"Ready: {model_name} (Scaler: {scaler_name}, {num_features} features)" # Changed "Loaded" to "Ready"
                print(f"  - Model: {model_name}")
                print(f"  - Scaler: {scaler_name}")
                print(f"  - Expected features ({num_features}): {metabolomics_artifacts.get(feature_key, [])[:5]}...")
        else:
            print(f"❌ ERROR: Metabolomics model file '{METABOLOMICS_MODEL_FILENAME}' not found.")
            metabolomics_model_status = f"Error: File '{METABOLOMICS_MODEL_FILENAME}' not found."
            metabolomics_artifacts = None
    except Exception as e:
        print(f"❌ ERROR loading metabolomics model bundle: {e}")
        traceback.print_exc()
        metabolomics_model_status = f"Error loading {METABOLOMICS_MODEL_FILENAME}: Check logs" # More generic error for UI
        metabolomics_artifacts = None

    print(f"Artifact loading complete. Clinical Status: {clinical_model_status}, Metabolomics Status: {metabolomics_model_status}") # Log final status

# Load artifacts when the Flask app starts
load_artifacts()

# --- Helper Functions ---
def preprocess_clinical_data(data_dict, expected_columns):
    """
    Converts input dictionary from JSON to a correctly ordered and typed numpy array
    for prediction, matching the structure used during training.
    """
    try:
        # Create DataFrame from input data (single row)
        input_df = pd.DataFrame([data_dict])

        # Convert boolean columns (came as True/False from JSON)
        bool_cols_expected = [
            'Sleep disorder', 'Wake up during night', 'Feel sleepy during day',
            'Caffeine consumption', 'Alcohol consumption', 'Smoking', 'Medical issue',
            'Ongoing medication', 'Smart device before bed', 'Blue-light filter',
            'Discomfort Eye-strain', 'Redness in eye', 'Itchiness/Irritation in eye'
        ]
        for col in bool_cols_expected:
            if col in input_df.columns:
                 # Map potentially missing values (None from JSON) or non-booleans robustly
                 input_df[col] = input_df[col].apply(lambda x: bool(x) if x is not None else False).astype(bool)


        # Ensure numeric columns are numeric (came as numbers from JSON, but check type)
        numeric_cols_expected = [
             'Age', 'Sleep duration', 'Sleep quality', 'Stress level', 'Heart rate',
             'Daily steps', 'Physical activity', 'Height', 'Weight', 'Average screen time',
             'Gender_F', 'Gender_M' # These were 0/1
        ]
        for col in numeric_cols_expected:
             if col in input_df.columns:
                 # Coerce invalid numbers (e.g., empty strings mistakenly sent) to NaN
                 input_df[col] = pd.to_numeric(input_df[col], errors='coerce')

        # Ensure all expected columns are present (order matters!)
        missing_cols = [col for col in expected_columns if col not in input_df.columns]
        if missing_cols:
            raise ValueError(f"Missing expected features after processing: {missing_cols}")

        # Reorder DataFrame columns to match the training order EXACTLY
        input_df_reordered = input_df[expected_columns]

        # Check for any NaNs introduced by coercion (e.g., if JS allowed empty number field)
        if input_df_reordered.isnull().values.any():
            nan_cols = input_df_reordered.columns[input_df_reordered.isnull().any()].tolist()
            raise ValueError(f"Invalid numeric input detected after preprocessing in columns: {nan_cols}. Please check inputs.")

        # Convert the single row DataFrame to a 2D numpy array (as expected by scaler/model)
        return input_df_reordered.values
    except KeyError as ke:
        raise ValueError(f"Data formatting error: Missing expected key {ke} during preprocessing.")
    except Exception as e:
        # Catch any other unexpected errors during preprocessing
        raise ValueError(f"Clinical data preprocessing failed: {e}")

# --- Routes ---
@app.route('/')
def home():
    """Serves the main HTML page from templates folder."""
    return render_template('index.html')

@app.route('/status', methods=['GET'])
def status():
    """Provides model status information for the frontend."""
    clinical_loaded = clinical_artifacts is not None
    metabolomics_loaded = metabolomics_artifacts is not None

    # Extract user-friendly error messages if models failed to load
    clinical_error_msg = None
    metabolomics_error_msg = None

    if not clinical_loaded:
        clinical_error_msg = clinical_model_status if clinical_model_status.startswith("Error:") else "Model failed to load"
        clinical_error_msg = clinical_error_msg.replace("Error: ", "") # Clean up prefix

    if not metabolomics_loaded:
        metabolomics_error_msg = metabolomics_model_status if metabolomics_model_status.startswith("Error:") else "Model failed to load"
        metabolomics_error_msg = metabolomics_error_msg.replace("Error: ", "") # Clean up prefix

    return jsonify({
        'clinical_model_loaded': clinical_loaded,
        'metabolomics_model_loaded': metabolomics_loaded,
        'clinical_error': clinical_error_msg,
        'metabolomics_error': metabolomics_error_msg
    })


@app.route('/predict/clinical', methods=['POST'])
def predict_clinical():
    """Handles predictions for the clinical model using loaded bundle."""
    global clinical_artifacts
    # Check if the clinical model bundle loaded successfully at startup
    if not clinical_artifacts:
        return jsonify({'error': f'Clinical model unavailable. Status: {clinical_model_status}'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data received.'}), 400

        print(f"Received clinical data (keys): {list(data.keys())}") # Log keys received

        # Preprocess: Convert dict to ordered numpy array, validate types
        expected_cols = clinical_artifacts['preprocessed_columns']
        features_np = preprocess_clinical_data(data, expected_cols)
        print(f"Preprocessed clinical features shape: {features_np.shape}")

        # Scale features IF a scaler exists in the bundle
        scaler = clinical_artifacts.get('scaler')
        features_to_predict = features_np # Default to unscaled
        if scaler:
            print("Applying clinical scaler...")
            features_to_predict = scaler.transform(features_np)
            print("Scaling complete.")
        else:
            print("No clinical scaler found/needed.")

        # Make prediction
        model = clinical_artifacts['model']
        print(f"Making clinical prediction using {type(model).__name__}...")
        prediction = model.predict(features_to_predict)

        # Get probability
        probability = 'N/A' # Default if no predict_proba
        if hasattr(model, 'predict_proba'):
            try:
                # Use [0][1] to get probability of the positive class (index 1) for the first sample ([0])
                probability = float(model.predict_proba(features_to_predict)[0][1])
                print(f"Clinical prediction probability: {probability}")
            except Exception as prob_e:
                print(f"⚠️ Could not get probability: {prob_e}")
                probability = 'N/A' # Indicate N/A if predict_proba fails unexpectedly

        prediction_value = int(prediction[0])
        print(f"Clinical prediction result: {prediction_value}")

        return jsonify({'prediction': prediction_value, 'probability': probability})

    except ValueError as ve:
         print(f"Clinical prediction ValueError: {ve}")
         return jsonify({'error': f'Invalid input data: {ve}'}), 400
    except Exception as e:
         print(f"❌ Unexpected Error during clinical prediction: {e}")
         traceback.print_exc()
         return jsonify({'error': 'An internal server error occurred during prediction.'}), 500

@app.route('/predict/metabolomics', methods=['POST'])
def predict_metabolomics():
    """Handles predictions for the metabolomics model using loaded bundle."""
    global metabolomics_artifacts
    if not metabolomics_artifacts:
        return jsonify({'error': f'Metabolomics model unavailable. Status: {metabolomics_model_status}'}), 503

    scaler = metabolomics_artifacts.get('scaler')
    if not scaler:
         return jsonify({'error': 'Metabolomics scaler is missing. Cannot proceed.'}), 500

    try:
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({'error': 'Invalid request: JSON body must contain a "features" key.'}), 400

        features_list = data['features']
        feature_key = 'selected_features' if 'selected_features' in metabolomics_artifacts else 'preprocessed_columns'
        expected_feature_count = len(metabolomics_artifacts.get(feature_key, []))
        if expected_feature_count == 0:
             return jsonify({'error': 'Internal configuration error: Metabolomics feature list missing.'}), 500

        if not isinstance(features_list, list):
             return jsonify({'error': f'Invalid input: "features" data must be a list.'}), 400
        if len(features_list) != expected_feature_count:
             return jsonify({'error': f'Invalid input: Expected {expected_feature_count} features, received {len(features_list)}.'}), 400

        try:
             features_np = np.array(features_list, dtype=float).reshape(1, -1)
             if np.isnan(features_np).any():
                 raise ValueError("Input contains non-numeric values.")
        except ValueError as num_e:
            return jsonify({'error': f'Invalid input: All features must be valid numbers. {num_e}'}), 400

        print(f"Received valid metabolomics features shape: {features_np.shape}")

        print("Applying metabolomics scaler...")
        features_scaled = scaler.transform(features_np)
        print("Scaling complete.")

        model = metabolomics_artifacts['model']
        print(f"Making metabolomics prediction using {type(model).__name__}...")
        prediction = model.predict(features_scaled)

        probability = 'N/A'
        if hasattr(model, 'predict_proba'):
            try:
                probability = float(model.predict_proba(features_scaled)[0][1])
                print(f"Metabolomics prediction probability: {probability}")
            except Exception as prob_e:
                print(f"⚠️ Could not get probability: {prob_e}")
                probability = 'N/A'

        prediction_value = int(prediction[0])
        print(f"Metabolomics prediction result: {prediction_value}")

        return jsonify({'prediction': prediction_value, 'probability': probability})

    except ValueError as ve:
         print(f"Metabolomics prediction ValueError: {ve}")
         return jsonify({'error': f'Invalid input data: {ve}'}), 400
    except Exception as e:
         print(f"❌ Unexpected Error during metabolomics prediction: {e}")
         traceback.print_exc()
         return jsonify({'error': 'An internal server error occurred during prediction.'}), 500

# --- Health Check Route ---
@app.route('/healthz')
def health_check():
    """Provides a simple health check endpoint for Render."""
    if clinical_artifacts and metabolomics_artifacts:
        return "OK", 200
    else:
        if not clinical_artifacts: print("Health Check Failed: Clinical artifacts not loaded.")
        if not metabolomics_artifacts: print("Health Check Failed: Metabolomics artifacts not loaded.")
        return "Service Unavailable: Models not fully loaded.", 503

# --- Main execution ---
if __name__ == '__main__':
    # Get port from environment variable, default to 8080 for Render compatibility
    port = int(os.environ.get("PORT", 8080))
    # Use debug=False for production/deployment
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    print(f"Starting Flask server on host 0.0.0.0, port {port} (Debug: {debug_mode})...")
    # Bind to 0.0.0.0 to be accessible externally (required by Render)
    app.run(host='0.0.0.0', port=port, debug=debug_mode)

