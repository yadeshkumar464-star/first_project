# Airline Passenger Satisfaction — End-to-End ML Project & React Web App

An end-to-end machine learning project trained on the **Airline Passenger Satisfaction** dataset (`129,880` rows, `24` columns), wrapped in a local **FastAPI** inference service and an interactive **React (Vite)** web application.

---

## Project Structure

```text
airline_website/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw dataset (129,880 rows x 24 columns)
├── notebooks/
│   └── ml_pipeline.py                       # Complete 11-step ML pipeline (RANDOM_STATE=42)
├── eda_charts/
│   ├── 01_target_distribution.png
│   ├── 02_satisfaction_by_categoricals.png
│   ├── 03_age_and_distance_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_service_ratings_vs_satisfaction.png
│   ├── 06_model_comparison.png
│   ├── 07_roc_curves.png
│   └── 08_feature_importance.png
├── models/
│   ├── best_model.joblib                    # Winning XGBClassifier model
│   ├── scaler.joblib                        # StandardScaler fitted on training set only
│   ├── encoders.joblib                      # LabelEncoders + Class one-hot metadata + median
│   ├── feature_columns.joblib               # Exact ordered list of 24 model features
│   └── model_metadata.json                  # Comparison metrics and top feature importances
├── backend/
│   ├── main.py                              # FastAPI server (/health and /predict)
│   └── requirements.txt                     # Backend Python dependencies
├── frontend/                                # React + Vite interactive UI
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── index.css
│       └── main.jsx
├── requirements.txt                         # Full Python environment dependencies
└── README.md
```

---

## Installation & Setup (Local Windows)

### 1. Python Dependencies
```powershell
pip install -r requirements.txt
```
*(If using Anaconda directly on this machine: `C:\ProgramData\anaconda3\python.exe -m pip install -r requirements.txt`.)*

### 2. Re-run the ML Pipeline (Optional — Artifacts Already Generated)
```powershell
python notebooks/ml_pipeline.py
```

### 3. Run the FastAPI Backend
From `backend/`:
```powershell
cd backend
uvicorn main:app --reload --port 8000
```
*(If `uvicorn` is not on your PATH, run `C:\ProgramData\anaconda3\python.exe -m uvicorn main:app --reload --port 8000`.)*

Verify health check:
- `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- `POST http://localhost:8000/predict` → accepts JSON with all 22 feature columns and returns `{"prediction": "satisfied" | "neutral or dissatisfied", "probability_satisfied": 0.9996}`

### 4. Run the React Frontend
From `frontend/` in a second terminal:
```powershell
cd frontend
npm install && npm run dev
```
*(Note: If Windows PowerShell blocks `npm.ps1` due to execution policy, use `npm.cmd install && npm.cmd run dev` or `cmd /c "npm install && npm run dev"`.)*

Open the URL printed by Vite (default: `http://localhost:5173`).

---

## Final Model Comparison (80/20 Stratified Split, `RANDOM_STATE = 42`)

| Model | Train Accuracy | Test Accuracy | Train-Test Gap | Precision | Recall | F1 Score | ROC-AUC | Fit Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **XGBoost (Winner)** | **0.9721** | **0.9650** | **0.0071** | **0.9741** | **0.9447** | **0.9592** | **0.9954** | Good Fit |
| Random Forest | 0.9740 | 0.9598 | 0.0143 | 0.9658 | 0.9407 | 0.9531 | 0.9936 | Good Fit |
| Decision Tree | 0.9549 | 0.9515 | 0.0035 | 0.9620 | 0.9249 | 0.9431 | 0.9890 | Good Fit |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 | Good Fit |

- **Winner:** **XGBoost** achieved the highest test accuracy (**96.50%**), F1 score (**0.9592**), and ROC-AUC (**0.9954**).
- **Overfitting/Underfitting Check:** Regularized hyperparameters (`max_depth`, `min_samples_leaf`, `subsample`, `colsample_bytree`, `reg_lambda`) kept all train-to-test accuracy gaps under `1.5%`, confirming strong generalization without overfitting or underfitting.

---

## Top Satisfaction Drivers (Step 11)

| Rank | Feature | XGBoost Importance | Random Forest Importance |
|---:|---|---:|---:|
| 1 | `Online Boarding` | 0.2655 | 0.1744 |
| 2 | `Class_Business` | 0.1586 | 0.0930 |
| 3 | `In-flight Wifi Service` | 0.1297 | 0.1591 |
| 4 | `Type of Travel` | 0.1079 | 0.0936 |
| 5 | `Customer Type` | 0.0595 | 0.0363 |
| 6 | `In-flight Entertainment` | 0.0546 | 0.0598 |
| 7 | `Check-in Service` | 0.0282 | — |
| 8 | `Ease of Online Booking` | 0.0276 | 0.0387 |

**Summary of Key Factors:**
Digital pre-flight and connectivity experiences dominate passenger satisfaction, with **Online Boarding** (`26.6%` importance in XGBoost, `17.4%` in Random Forest) and **In-flight Wifi Service** (`13.0%` in XGBoost, `15.9%` in Random Forest) consistently ranking among the top three predictors. Cabin and trip context—specifically flying in **Business Class** (`15.9%`) and **Type of Travel** (`Business` vs `Personal`, `10.8%`)—also strongly separate satisfied passengers from neutral/dissatisfied ones. **Customer Type** (`Returning` vs `First-time`, `6.0%`) further shapes expectations, as returning passengers exhibit significantly higher baseline satisfaction. Among onboard comfort amenities, **In-flight Entertainment** (`5.5%`), **Check-in Service** (`2.8%`), **Ease of Online Booking** (`2.8%`), **Cleanliness** (`2.5%`), and **Leg Room Service** (`2.3%`) provide secondary lifts, whereas flight delays and gender carry comparatively minor predictive weight once service ratings are known.
