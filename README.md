# Solar AI + AR Platform — AI/ML Internship Assignment

**Submitted by:** GARVIT GUPTA  
**Date:** March 2026  
**Assignment:** AI/ML Internship — Solar AI + AR Platform (Advanced)

---

## Project Overview

This project builds a complete solar energy prediction and panel placement system.
It covers data generation, machine learning, API deployment, and device optimization
across 5 tasks — each with working code, line-by-line comments, and clear justification
of every decision made.

---

## Folder Structure

```
BluthSolarSubmission/
├── task1_solar_prediction.py     # ML models: Linear Regression vs Random Forest
├── task2_panel_placement.py      # Grid-based smart panel placement algorithm
├── task3_api_deployment.py       # Flask REST API with full input validation
├── task4_synthetic_data.py       # Synthetic dataset generation (1000 rows)
├── task5_optimization.py         # Model optimization for 2GB RAM devices
├── synthetic_data.csv            # Generated dataset used across tasks
└── README.md                     # This file
```

---

## How to Run

### Install dependencies
```bash
pip install pandas numpy scikit-learn flask joblib matplotlib seaborn psutil pygments
```

### Run in order (Task 4 must run first — it generates the dataset)
```bash
python task4_synthetic_data.py     # Generates synthetic_data.csv
python task1_solar_prediction.py   # Trains models, saves best_model.pkl
python task2_panel_placement.py    # Panel placement on a 7x7 roof grid
python task3_api_deployment.py     # Runs API tests (no server started)
python task5_optimization.py       # Compares optimized models
```

### To start the live API server (Task 3)
```bash
python task3_api_deployment.py --serve
```
Then in a second terminal:
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"temperature\": 32, \"irradiance\": 850, \"cloud_cover\": 12}"
```

---

## Task 4 — Synthetic Data Generation

### What it does
Generates 1000 rows of realistic solar energy data with 6 columns:
`month`, `temperature`, `irradiance`, `cloud_cover`, `humidity`, `solar_output`

### Key decisions
- **Sine wave for seasonality:** Used `np.sin()` to model summer peaks and winter
  dips in irradiance and temperature — more realistic than random uniform values.
- **Correlated humidity:** Humidity is 50% correlated with cloud cover because
  cloudy days are genuinely more humid in real weather patterns.
- **Gaussian noise on output:** Added `np.random.normal(0, 0.3)` noise to simulate
  real-world measurement error — clean data would be unrealistically perfect.
- **np.clip() on all columns:** Prevents physically impossible values
  (e.g. negative irradiance, humidity above 100%).
- **Random seed 42:** Ensures the exact same dataset is generated every run —
  critical for reproducibility when others review the submission.

### Seasonal variation confirmed
```
Month 1  (Jan): 3.06 kWh avg    ← winter, low sun
Month 6  (Jun): 4.45 kWh avg    ← summer, peak sun
Month 11 (Nov): 3.35 kWh avg    ← autumn, dropping off
```

### Limitations
1. Formula for `solar_output` is simplified — real output also depends on panel
   tilt, dust accumulation, inverter efficiency, and shading geometry.
2. Rows are independent — real solar data has time-series autocorrelation
   (today's weather is related to yesterday's).
3. Sine-wave seasonality assumes a mid-latitude location. Equatorial regions
   have far less seasonal variation; polar regions have far more.
4. Distributions are uniform/normal. Real weather follows skewed distributions
   (e.g. Weibull for wind, Beta for cloud cover fraction).

---

## Task 1 — Solar Prediction System

### What it does
Loads `synthetic_data.csv`, trains two models, compares them, selects the best
one, and predicts solar output for the assignment test input.

### Models trained
| Model | R² | RMSE |
|---|---|---|
| Linear Regression | **0.9444** ✅ | **0.303 kWh** |
| Random Forest | 0.9319 | 0.335 kWh |

### Why Linear Regression won
Linear Regression outperformed Random Forest because the `solar_output` formula
in Task 4 was built as a linear combination of features. LR found this relationship
directly. In real-world solar data with complex nonlinear patterns (e.g. shading
interactions, inverter efficiency curves), Random Forest would likely win.

### Cross-validation results
5-fold CV on the training set confirmed the result was not a lucky split:
```
R² per fold : [0.9560, 0.9479, 0.9590, 0.9444, 0.9491]
Mean R²     : 0.9513  ±  0.0054
```
A standard deviation of 0.005 across folds confirms the model generalises
consistently — not just performing well on one particular split.

### Overfitting check
```
Train R² = 0.9526   Test R² = 0.9444   Gap = 0.008
```
A gap of 0.008 is negligible. No regularization was needed. Ridge/Lasso were
considered but adding them would introduce complexity with zero measurable benefit.

### Test prediction
```
Input : temperature=32°C, irradiance=850 W/m², cloud_cover=12%, humidity=40%
Output: 6.011 kWh
```

### Failure cases
| Case | Prediction | Problem |
|---|---|---|
| Irradiance = 0 (night) | -0.296 kWh | LR predicts negative — physically impossible |
| Cloud cover = 90% | -1.577 kWh | Linear model extrapolates below zero |
| Irradiance = 1200 W/m² | 9.39 kWh | Outside training range — accuracy drops |

**Fix for negative predictions:** Add `max(0, prediction)` as a post-processing
rule — if irradiance < 10, output = 0 regardless of model output.

### Key decisions
- **Features used:** `temperature`, `irradiance`, `cloud_cover`, `humidity`.
  `month` was excluded because its seasonal effect is already captured indirectly
  through temperature and irradiance values. Including it could cause the model
  to overfit to season labels rather than learning the underlying physics.
- **StandardScaler for LR only:** Linear Regression is sensitive to feature scale
  (irradiance ranges 200-1000 vs humidity 20-95). Random Forest uses decision
  tree splits and is scale-invariant, so scaling was not applied to it.
- **80/20 train/test split:** Industry standard. Gives 200 unseen test rows for
  reliable evaluation without wasting too much training data.

---

## Task 2 — Smart Panel Placement

### What it does
Takes a 2D roof grid (`0`=free, `1`=obstacle) and returns the top 5 best
positions to place solar panels, scored by 3 weighted factors.

### Scoring logic
Each free cell is scored on a weighted combination of:

| Factor | Weight | Rationale |
|---|---|---|
| Sunlight score | 50% | Top rows receive more direct sunlight (south-facing roof) |
| Obstacle distance | 30% | Cells near chimneys/vents get shaded — penalised |
| Centrality score | 20% | Centre positions are structurally more stable than edges |

**Final score** = 0.50 × sunlight + 0.30 × obstacle_distance + 0.20 × centrality

All scores normalised to [0, 1] so weights are directly comparable.

### Top 5 results on the 7×7 test grid
```
Rank  Row  Col  Sunlight  Obstacle  Centrality  Final
  1     0    3     1.000     0.083       0.500   0.625
  2     0    4     1.000     0.083       0.333   0.592
  3     0    5     1.000     0.167       0.167   0.583
  4     0    6     1.000     0.250       0.000   0.575
  5     1    3     0.833     0.083       0.667   0.575
```

### Edge cases handled
- **Fully blocked roof:** Detected before scoring — exits with a clear error message
- **Fewer than 5 free cells:** `TOP_N` adjusted dynamically to match available cells
- **No obstacles anywhere:** Obstacle score defaults to 1.0 (no shading penalty)
- **Any grid size:** No hardcoded dimensions — works on 3×3 or 100×100 equally
- **Single free cell:** Returns that one cell as the only option

### Modification for low-sunlight regions
In regions with diffuse, low-angle light (northern Europe, high altitude):
```python
W_SUNLIGHT    = 0.25   # Down from 0.50 — row position matters less with diffuse light
W_OBSTACLE    = 0.50   # Up from 0.30 — shading is more damaging when light is scarce
W_CENTRALITY  = 0.25   # Up from 0.20 — stability matters more in harsh weather
```
Also add a tilt optimisation factor: steeper panel angles (60-90°) better
capture low-elevation winter sun in these regions.

---

## Task 3 — Model Deployment (Flask API)

### What it does
Serves the trained model as a REST API with full input validation, fallback
handling, and production-ready error responses.

### Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Get solar output prediction |
| GET | `/health` | Check server and model status |

### Request format
```json
POST /predict
{
    "temperature": 32,
    "irradiance":  850,
    "cloud_cover": 12,
    "humidity":    40
}
```
`humidity` is optional — defaults to 50 if not provided.

### Response format
```json
{
    "status": "success",
    "predicted_solar_output_kwh": 6.011,
    "model_used": "LinearRegression",
    "inputs_received": {...},
    "used_fallback": false,
    "warnings": []
}
```

### Input validation — all cases handled
| Case | HTTP Code | Behaviour |
|---|---|---|
| Valid input | 200 | Returns prediction |
| Missing required field | 400 | Lists exactly which fields are missing |
| Invalid type (e.g. `"hot"`) | 422 | Names the field and shows what was received |
| Out-of-range value | 200 + warning | Predicts but flags reduced accuracy |
| ML model crashes | 200 + warning | Falls back to rule-based formula |

### Fallback handling
If the ML model fails for any reason (corrupt file, version mismatch, unexpected
input), a physics-inspired formula runs instead:
```
output = 0.008 × irradiance − 0.04 × cloud_cover − 0.01 × max(0, temp−25) − 0.005 × humidity
```
The API **always returns a useful response** — it never returns a blank 500 error.

### Key decisions
- **Model loaded at startup, not per request:** Loading from disk on every request
  would add ~50ms per call. Loading once at startup means inference stays under 2ms.
- **`force=True` in `request.get_json()`:** Parses JSON even if the client forgot
  to set `Content-Type: application/json` — more forgiving for real-world clients.
- **Warn on out-of-range, don't reject:** The API still predicts for edge values
  but tells the client the accuracy may be reduced. Hard rejection would break
  legitimate use cases in extreme climates.

### Scaling to 10,000 users
Current single Flask dev server handles ~50-100 requests/second. For 10,000
concurrent users:

1. **Gunicorn** (production WSGI server): `gunicorn -w 4 -k gevent task3_api_deployment:app`
2. **Nginx** as a load balancer in front of multiple Gunicorn instances
3. **Horizontal scaling**: 3-5 servers × 4 workers = 20 parallel workers
4. **Redis cache**: Cache frequent identical inputs (e.g. temp=32, irrad=850) — cache hit returns in <1ms
5. **Rate limiting**: 100 requests/minute per IP via Flask-Limiter to prevent abuse

```
User → Nginx (Load Balancer) → [Server 1..N: Gunicorn + Flask] → Redis Cache → ML Model
```

---

## Task 5 — Optimization for Low-End Devices (2GB RAM)

### What it does
Compares 4 model variants on accuracy, prediction speed, and file size to find
the best model for a resource-constrained device.

### Full comparison (actual measured results)
| Model | R² | RMSE | Speed | Size |
|---|---|---|---|---|
| Linear Regression (baseline) | 0.9444 | 0.303 kWh | 1.22 ms | 1.42 KB |
| **Ridge Regression ✅** | **0.9444** | **0.303 kWh** | **1.24 ms** | **1.39 KB** |
| Compressed RF (10 trees) | 0.8955 | 0.415 kWh | 2.28 ms | 49 KB |
| Full RF (100 trees) | 0.9319 | 0.335 kWh | 9.12 ms | 5,074 KB |

### Recommended model: Ridge Regression
- Identical accuracy to full Linear Regression (R² = 0.9444)
- 1.39 KB file size — fits in a text message
- 1.24 ms prediction time — negligible on any hardware
- L2 regularization adds robustness for free with no accuracy cost

### Standout insight
The Full Random Forest is **5MB** — 3600× larger than Ridge Regression —
while being **less accurate** (R² 0.9319 vs 0.9444). For a 2GB RAM device,
Ridge is the clear winner with no trade-off required.

### Speed vs accuracy trade-off
- Compressed RF (10 trees): R² drops from 0.93 → 0.90 — acceptable for many
  use cases but not worth it here since LR is already better.
- General rule: if compression causes <2-3% R² drop → worth it. If >5% drop
  → keep full model or use API instead.

### On-device vs API
| | On-Device | API |
|---|---|---|
| **Works offline** | ✅ Yes | ❌ No |
| **Latency** | ~1ms | ~50-200ms (network) |
| **Model update** | Requires app update | Change server file instantly |
| **RAM usage** | Limited by device | Unlimited (server-side) |
| **Privacy** | Data stays local | Data sent over network |
| **Best for** | IoT, mobile, rural | Dashboards, cloud platforms |

**Verdict for this project:** Ridge Regression at 1.39 KB is so lightweight that
on-device deployment is the obvious choice. Use the API (Task 3) only when the
model grows beyond ~50MB or requires frequent retraining.

### Limitations
1. Dataset is synthetic and near-linear — LR always wins here. On real solar data
   with complex nonlinear patterns, the RF compression trade-off would be more meaningful.
2. Speed was measured on a development machine — a Raspberry Pi or similar 2GB
   device would be 5-10× slower.
3. int8 quantization (converting float32 weights to integers) was not implemented —
   this could reduce model size by a further 4× with minimal accuracy loss.

---

## Overall Limitations & Improvements

### Limitations across all tasks
1. **Synthetic data:** All models trained on artificially generated data. Real-world
   performance would require validation against actual solar panel readings.
2. **No time-series modelling:** Rows are treated as independent. A real system
   would use LSTM or ARIMA to model hour-by-hour or day-by-day solar patterns.
3. **Fixed panel size:** Task 2 assumes one panel per grid cell. Real placement
   must account for panel dimensions, inter-row spacing, and structural load limits.
4. **No retraining pipeline:** Models are trained once. A production system needs
   automated retraining as new data arrives (panel degradation, climate shifts).

### Potential improvements
1. Use real PVGIS or NASA POWER solar irradiance datasets instead of synthetic data
2. Add LSTM-based time-series forecasting for hourly/daily output prediction
3. Integrate satellite roof imagery for automatic grid generation in Task 2
4. Add model versioning (MLflow) so every retrain is tracked and reversible
5. Add authentication (API keys) to the Flask API for production security

---

*All code files are fully commented line-by-line as required by the assignment.*