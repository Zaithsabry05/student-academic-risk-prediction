# Student Academic Risk Prediction — Real World Application

This wraps the trained ML model from the Week 2 portfolio project into a
real-world application with a **FastAPI backend** (serves the model) and a
**Flask frontend** (web UI).

## Project Structure
```
week 04/
├── student_academic_risk_model.pkl   # Trained scikit-learn Pipeline
├── student_academic_risk_raw_dataset.csv
├── Student_Academic_Risk_Prediction.ipynb
├── requirements.txt
├── backend/
│   └── main.py                       # FastAPI app (port 8000)
└── frontend/
    ├── app.py                        # Flask app (port 5000)
    └── templates/
        ├── index.html                # Input form
        └── result.html               # Prediction result
```

## Quick Start

### 1. Install dependencies
```powershell
pip install -r requirements.txt
```

### 2. Start the FastAPI backend
Open a terminal in `week 04/backend/`:
```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
The API will be available at `http://127.0.0.1:8000` (docs at `/docs`).

### 3. Start the Flask frontend
Open a second terminal in `week 04/frontend/`:
```powershell
python app.py
```
The UI will be available at `http://127.0.0.1:5000`.

### 4. Use the app
- Open `http://127.0.0.1:5000` in your browser
- Fill in the student details and click **Predict Risk**
- View the prediction (At Risk / Not At Risk), probability, and risk band

## API Reference

### `POST /predict`
Send a JSON object with the student's features:
```json
{
  "Study_Hours": 3.5,
  "Attendance": 85,
  "Assignment_Completion": 78,
  "Previous_Score": 72,
  "Sleep_Hours": 7,
  "Internet_Access": "Yes",
  "Part_Time_Job": "No",
  "Commute_Minutes": 30
}
```
Response:
```json
{
  "prediction": 1,
  "prediction_label": "At Risk",
  "probability_at_risk": 0.742,
  "risk_level": "High"
}
```

### `GET /health`
Returns `{"status": "healthy", "model_loaded": true}`.

## Notes
- The backend and frontend run on different ports; CORS is enabled on FastAPI
  so the Flask frontend can call the API.
- The model pipeline (preprocessing + Random Forest) is loaded once at
  FastAPI startup and reused for every request.
- For production, restrict `allow_origins` in `backend/main.py` to your
  frontend domain and set a strong `SECRET_KEY` for Flask.
