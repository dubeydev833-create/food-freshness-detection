# FreshCheck AI — Binary Food Freshness Detection

FreshCheck AI is a computer vision and deep learning application that assesses food freshness using a binary MobileNetV2 classifier.

## Supported Categories
- Fruits
- Vegetables

## Classification Classes

| Index | Class |
|---|---|
| 0 | Fresh |
| 1 | Spoiled |

Meat, Dairy, and Moderate classification are not currently supported.

## Model and Preprocessing Contract
- Architecture: MobileNetV2
- Color space: RGB
- Image dimensions: 224 × 224
- Tensor dtype: float32
- Normalization: (pixel / 127.5) - 1.0
- Input shape: (None, 224, 224, 3)
- Output shape: (None, 2)
- Output order: Fresh, Spoiled

## Team Responsibilities
- Member 1 — Machine Learning: Dataset preparation, model architecture, training, and evaluation.
- Member 2 — Computer Vision and Inference: Image preprocessing, visual feature extraction, metadata validation, and inference engine.
- Member 3 — Backend: FastAPI, request validation, inference orchestration, and SQLite prediction history.
- Member 4 — Frontend: Streamlit dashboard, analyzer, results, history, analytics, recommendations, and backend integration.

## Project Structure
- ml_model/ — Model training, evaluation, and dataset preparation.
- image_processing/ — Image preprocessing, feature extraction, metadata, inference, and pipeline.
- backend/ — FastAPI application, routes, services, schemas, and database.
- frontend/ — Streamlit interface and API client.
- tests/ — Automated tests.

## Running the Backend

Install dependencies:

    pip install -r backend/requirements.txt

Configure the trained model path using MODEL_PATH or FRESHCHECK_MODEL_PATH. The default is models/freshcheck_model.keras.

Start the backend:

    uvicorn backend.main:app --reload --port 8000

API documentation: http://127.0.0.1:8000/docs

## Running the Frontend

Install dependencies:

    pip install -r frontend/requirements.txt

Start Streamlit from the project root:

    streamlit run frontend/app.py

Start the backend before using live prediction and history features.

## Running Tests

Backend and image-processing tests:

    python -m pytest tests -q

Frontend tests:

    python -m pytest tests/test_frontend.py -q

ML tests:

    python -m pytest ml_model/tests -q

## Important Model Note

Automated tests may use mocks or test doubles. Real-model inference requires the trained binary .keras model, a valid model path, and compatible TensorFlow dependencies.

Predictions are image-classification outputs and are not a guarantee that food is safe to consume.
