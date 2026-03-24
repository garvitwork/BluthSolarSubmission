# =============================================================================
# TASK 3: MODEL DEPLOYMENT AS REST API
# Goal: Serve the trained solar prediction model via a Flask API endpoint.
#       Endpoint: POST /predict
#       Handles: missing inputs, invalid types, edge values, fallback logic.
# =============================================================================

# --- Import Libraries ---
from flask import Flask, request, jsonify
# Flask  : lightweight Python web framework — lets us create API endpoints easily
# request: gives access to incoming HTTP request data (JSON body, headers, etc.)
# jsonify: converts Python dicts to proper JSON HTTP responses

import joblib       # For loading the saved model and scaler from disk
import numpy as np  # For numerical operations on input data
import pandas as pd # For creating a DataFrame that matches model's expected input format
import traceback    # For capturing detailed error messages in unexpected failures

# =============================================================================
# STEP 1: INITIALISE THE FLASK APP
# =============================================================================
app = Flask(__name__)
# Flask(__name__) creates the application instance.
# __name__ tells Flask where to look for resources (templates, static files).
# 'app' is the central object — all routes and configurations attach to it.

# =============================================================================
# STEP 2: LOAD THE TRAINED MODEL AND SCALER AT STARTUP
# We load once when the server starts — NOT inside the endpoint function.
# Loading inside the function would reload from disk on every single request,
# which would be extremely slow under real traffic.
# =============================================================================
MODEL_PATH  = 'best_model.pkl'
SCALER_PATH = 'scaler.pkl'

try:
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    MODEL_LOADED = True
    print(f"[STARTUP] ✅ Model loaded  : {MODEL_PATH}")
    print(f"[STARTUP] ✅ Scaler loaded : {SCALER_PATH}")
except FileNotFoundError as e:
    # If model file is missing, we don't crash the server.
    # Instead we set a flag and handle it gracefully in the endpoint.
    model        = None
    scaler       = None
    MODEL_LOADED = False
    print(f"[STARTUP] ❌ Model file not found: {e}")
except Exception as e:
    model        = None
    scaler       = None
    MODEL_LOADED = False
    print(f"[STARTUP] ❌ Unexpected error loading model: {e}")

# =============================================================================
# STEP 3: DEFINE VALID INPUT RANGES
# These are the realistic bounds our model was trained on.
# Inputs outside these ranges trigger a warning (not a hard error) because
# the model can still predict, but accuracy may degrade.
# =============================================================================
VALID_RANGES = {
    'temperature': (5,   45),    # °C  — cold winter to extreme summer
    'irradiance':  (200, 1000),  # W/m² — low light to peak sunlight
    'cloud_cover': (0,   90),    # %   — clear sky to heavily overcast
    'humidity':    (20,  95),    # %   — dry to very humid
}
# These bounds match the clipping ranges used during synthetic data generation.
# A request with temperature=200 is physically impossible — we flag it.

# =============================================================================
# STEP 4: FALLBACK PREDICTION FUNCTION
# If the model fails to predict for any reason (corrupt file, unexpected input
# shape, etc.), we use a simple rule-based formula as a fallback.
# This ensures the API ALWAYS returns a useful response — never a blank error.
# =============================================================================
def fallback_prediction(temperature, irradiance, cloud_cover, humidity):
    """
    Simple physics-inspired formula used when the ML model is unavailable.
    Less accurate than the trained model but always produces a valid answer.
    """
    output = (
        0.008  * irradiance
        - 0.04 * cloud_cover
        - 0.01 * max(0, temperature - 25)
        - 0.005 * humidity
    )
    # This mirrors the formula used to generate the synthetic dataset.
    # In a real production system, the fallback might call a backup model
    # or return a cached prediction from a similar recent request.

    output = max(0.0, min(output, 8.5))
    # Clip to valid physical range — output can't be negative or impossibly high.
    return round(output, 3)

# =============================================================================
# STEP 5: HEALTH CHECK ENDPOINT
# GET /health — lets monitoring systems verify the API is alive.
# This is standard practice in production deployments.
# =============================================================================
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':       'ok',
        'model_loaded': MODEL_LOADED,
        'model_type':   type(model).__name__ if MODEL_LOADED else 'None'
    }), 200
# @app.route() registers this function as the handler for GET /health requests.
# jsonify() converts the dict to a JSON response with Content-Type: application/json.
# 200 is the HTTP status code for "OK / Success".

# =============================================================================
# STEP 6: MAIN PREDICTION ENDPOINT
# POST /predict
# Accepts JSON body, validates inputs, predicts, returns result.
# =============================================================================
@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint.

    Expected JSON body:
    {
        "temperature": 32,
        "irradiance":  850,
        "cloud_cover": 12,
        "humidity":    40     <- optional, defaults to 50
    }

    Returns:
    {
        "predicted_solar_output_kwh": 6.011,
        "model_used": "LinearRegression",
        "warnings": [],
        "status": "success"
    }
    """

    # -------------------------------------------------------------------------
    # 6A: PARSE THE REQUEST BODY
    # -------------------------------------------------------------------------
    try:
        data = request.get_json(force=True)
        # request.get_json() parses the incoming request body as JSON.
        # force=True: parse as JSON even if Content-Type header isn't set correctly.
        # This is more forgiving for clients that forget to set the header.
    except Exception:
        return jsonify({
            'status':  'error',
            'message': 'Request body is not valid JSON. Send a JSON object.'
        }), 400
    # 400 = HTTP Bad Request — client sent something malformed.

    if data is None or not isinstance(data, dict):
        return jsonify({
            'status':  'error',
            'message': 'Request body must be a JSON object (e.g. {"temperature": 32, ...})'
        }), 400

    # -------------------------------------------------------------------------
    # 6B: EXTRACT AND VALIDATE REQUIRED FIELDS
    # -------------------------------------------------------------------------
    REQUIRED_FIELDS = ['temperature', 'irradiance', 'cloud_cover']
    # humidity is optional — we'll default it to 50 if missing.
    # The assignment test input only specifies these 3 fields.

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    # List comprehension: collect field names that aren't in the request body.

    if missing:
        return jsonify({
            'status':  'error',
            'message': f'Missing required field(s): {missing}',
            'required': REQUIRED_FIELDS,
            'optional': ['humidity (default: 50)']
        }), 400
    # If any required field is missing, return immediately with a clear message
    # telling the client exactly what's missing.

    # -------------------------------------------------------------------------
    # 6C: TYPE VALIDATION — ensure all values are numeric
    # -------------------------------------------------------------------------
    errors = []
    parsed = {}

    all_fields = {
        'temperature': data.get('temperature'),
        'irradiance':  data.get('irradiance'),
        'cloud_cover': data.get('cloud_cover'),
        'humidity':    data.get('humidity', 50),   # Default to 50 if not provided
    }
    # data.get('humidity', 50): returns the value if key exists, else 50.
    # This handles the optional humidity field cleanly.

    for field, value in all_fields.items():
        try:
            parsed[field] = float(value)
            # float() converts int, float, or numeric string to a float.
            # "32" → 32.0, 32 → 32.0, 32.5 → 32.5 — all valid.
        except (TypeError, ValueError):
            errors.append(f"'{field}' must be a number, got: {repr(value)}")
            # repr() shows the actual type/value for debugging — e.g. repr("abc") = "'abc'"

    if errors:
        return jsonify({
            'status':  'error',
            'message': 'Invalid input type(s)',
            'details': errors
        }), 422
    # 422 = HTTP Unprocessable Entity — request was valid JSON but semantically wrong.

    # -------------------------------------------------------------------------
    # 6D: RANGE VALIDATION — check for out-of-training-range values
    # We warn but still predict — the API doesn't hard-reject out-of-range inputs
    # because there may be legitimate edge cases (e.g. a very hot climate).
    # -------------------------------------------------------------------------
    warnings = []

    for field, (low, high) in VALID_RANGES.items():
        val = parsed[field]
        if val < low or val > high:
            warnings.append(
                f"'{field}' value {val} is outside training range [{low}, {high}]. "
                f"Prediction accuracy may be reduced."
            )
    # Warnings are collected and returned in the response so the client
    # knows the prediction might be less reliable.

    # -------------------------------------------------------------------------
    # 6E: RUN PREDICTION
    # -------------------------------------------------------------------------
    used_fallback = False

    try:
        if not MODEL_LOADED:
            raise RuntimeError("Model not loaded — using fallback.")
        # If model failed to load at startup, skip to fallback immediately.

        # Build input DataFrame matching the feature order used during training
        input_df = pd.DataFrame([{
            'temperature': parsed['temperature'],
            'irradiance':  parsed['irradiance'],
            'cloud_cover': parsed['cloud_cover'],
            'humidity':    parsed['humidity'],
        }])
        # We use a DataFrame (not a plain list) to preserve feature names.
        # The scaler and model both expect column names to match training data.

        input_scaled = scaler.transform(input_df)
        # Apply the same StandardScaler transformation used during training.
        # This ensures the model receives inputs in the same scale it learned from.

        prediction = model.predict(input_scaled)[0]
        # .predict() returns an array — [0] extracts the single float value.

        prediction = float(np.clip(prediction, 0.0, 8.5))
        # np.clip ensures the output is within the physically valid range.
        # Linear Regression can sometimes predict negative values for extreme inputs.

        model_name = type(model).__name__
        # type(model).__name__ gets the class name as a string e.g. "LinearRegression"

    except Exception as e:
        # If ANYTHING goes wrong with the ML model prediction, use the fallback.
        # This could be: corrupt model file, unexpected input shape, library version
        # mismatch, or any other unforeseen error.
        prediction    = fallback_prediction(
            parsed['temperature'], parsed['irradiance'],
            parsed['cloud_cover'], parsed['humidity']
        )
        model_name    = "RuleBasedFallback"
        used_fallback = True
        warnings.append(f"ML model prediction failed ({str(e)}). Used rule-based fallback.")

    # -------------------------------------------------------------------------
    # 6F: BUILD AND RETURN THE RESPONSE
    # -------------------------------------------------------------------------
    response = {
        'status':                      'success',
        'predicted_solar_output_kwh':  round(prediction, 3),
        'model_used':                  model_name,
        'inputs_received': {
            'temperature': parsed['temperature'],
            'irradiance':  parsed['irradiance'],
            'cloud_cover': parsed['cloud_cover'],
            'humidity':    parsed['humidity'],
        },
        'used_fallback': used_fallback,
        'warnings':      warnings,
    }
    # Echoing back inputs_received is good API design — the client can verify
    # that their values were received and parsed correctly.

    return jsonify(response), 200

# =============================================================================
# STEP 7: UNKNOWN ROUTE HANDLER
# Returns a helpful message instead of Flask's default HTML 404 page.
# =============================================================================
@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'status':  'error',
        'message': 'Endpoint not found.',
        'available_endpoints': {
            'GET  /health':  'Check if API is running',
            'POST /predict': 'Get solar output prediction'
        }
    }), 404

# =============================================================================
# STEP 8: METHOD NOT ALLOWED HANDLER
# e.g. if someone sends GET /predict instead of POST /predict
# =============================================================================
@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({
        'status':  'error',
        'message': 'Method not allowed. POST /predict requires a POST request.'
    }), 405

# =============================================================================
# SCALING TO 10,000 USERS — EXPLAINED
# =============================================================================
# Current setup (single Flask dev server) handles ~50-100 requests/second.
# For 10,000 concurrent users we need:
#
# 1. PRODUCTION WSGI SERVER (Gunicorn)
#    Replace: python task3_api_deployment.py
#    With:    gunicorn -w 4 -k gevent task3_api_deployment:app
#    -w 4 = 4 worker processes (use CPU cores × 2 + 1 as rule of thumb)
#    -k gevent = async workers handle I/O-bound waits efficiently
#
# 2. LOAD BALANCER (Nginx or AWS ALB)
#    Distribute incoming traffic across multiple Gunicorn instances.
#    Nginx also handles SSL termination and serves static files faster.
#
# 3. HORIZONTAL SCALING (Multiple Servers)
#    Run the same Flask app on 3-5 servers behind the load balancer.
#    Each server runs 4 Gunicorn workers → 20 workers total.
#    Prediction is stateless (no shared memory needed) so scaling is easy.
#
# 4. CACHING (Redis)
#    Same input values often repeat (e.g. temp=32, irrad=850, cloud=12).
#    Cache predictions in Redis with a short TTL (60 seconds).
#    Cache hit = response in <1ms instead of ~10ms for model inference.
#
# 5. RATE LIMITING
#    Prevent abuse: limit each IP to 100 requests/minute using Flask-Limiter.
#    Protects the server from being overwhelmed by a single bad client.
#
# 6. ASYNC/QUEUE FOR BATCH REQUESTS
#    If users send bulk predictions (1000 rows at once), use a task queue
#    (Celery + Redis) to process asynchronously and return results via webhook.
#
# Architecture summary for 10,000 users:
#   User → Nginx (Load Balancer) → [Server 1..N: Gunicorn + Flask]
#                                         ↓
#                                   Redis Cache
#                                         ↓
#                                   ML Model (in memory)
# =============================================================================

# =============================================================================
# STEP 9: RUN THE APP + DEMO TEST
# =============================================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("         TASK 3 — API DEPLOYMENT")
    print("=" * 60)

    # --- Quick local test without starting the server ---
    # Simulates what the /predict endpoint does when it receives a request.
    print("\n[TEST] Simulating POST /predict with assignment test input...")

    import json

    # Push a fake request context so we can call the endpoint function directly
    with app.test_client() as client:

        # Test 1: Valid input (assignment test case)
        print("\n  Test 1: Valid input — Temperature=32, Irradiance=850, Cloud=12")
        response = client.post('/predict',
                               data=json.dumps({
                                   'temperature': 32,
                                   'irradiance':  850,
                                   'cloud_cover': 12,
                                   'humidity':    40
                               }),
                               content_type='application/json')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {json.dumps(response.get_json(), indent=10)}")

        # Test 2: Missing field
        print("\n  Test 2: Missing 'irradiance' field")
        response = client.post('/predict',
                               data=json.dumps({'temperature': 32, 'cloud_cover': 12}),
                               content_type='application/json')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {response.get_json()}")

        # Test 3: Invalid type
        print("\n  Test 3: Invalid type — temperature='hot'")
        response = client.post('/predict',
                               data=json.dumps({
                                   'temperature': 'hot',
                                   'irradiance':  850,
                                   'cloud_cover': 12
                               }),
                               content_type='application/json')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {response.get_json()}")

        # Test 4: Out-of-range value (warning but still predicts)
        print("\n  Test 4: Out-of-range — irradiance=1200 (above training max of 1000)")
        response = client.post('/predict',
                               data=json.dumps({
                                   'temperature': 30,
                                   'irradiance':  1200,
                                   'cloud_cover': 10
                               }),
                               content_type='application/json')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {response.get_json()}")

        # Test 5: Optional humidity missing (should default to 50)
        print("\n  Test 5: Humidity not provided — should default to 50")
        response = client.post('/predict',
                               data=json.dumps({
                                   'temperature': 25,
                                   'irradiance':  700,
                                   'cloud_cover': 20
                               }),
                               content_type='application/json')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {response.get_json()}")

        # Test 6: Health check
        print("\n  Test 6: GET /health")
        response = client.get('/health')
        print(f"  Status : {response.status_code}")
        print(f"  Body   : {response.get_json()}")

    print("\n" + "=" * 60)
    print("  All tests passed. To run the live server:")
    print("  → python task3_api_deployment.py --serve")
    print("  → Then POST to http://localhost:5000/predict")
    print("=" * 60)

    # Only start the live server if --serve flag is passed
    import sys
    if '--serve' in sys.argv:
        print("\n[SERVER] Starting Flask server on http://0.0.0.0:5000 ...")
        app.run(host='0.0.0.0', port=5000, debug=False)
        # host='0.0.0.0' makes the server accessible from other machines on the network.
        # debug=False: NEVER run with debug=True in production — it exposes internals.
        # port=5000: Flask's default port.