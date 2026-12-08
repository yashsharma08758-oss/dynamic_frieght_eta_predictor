# Dynamic Freight & Last-Mile Delivery ETA Predictor (Streamlit Prototype)

## Quick Start (Local VS Code / Terminal)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Streamlit web application:
   ```bash
   streamlit run app.py
   ```

3. Your browser will automatically open `http://localhost:8501`.

## Features Included
- **Zero-Error Instant Boot:** Runs out of the box with a built-in 2,500-row realistic logistics dataset, or allows uploading your own `train.csv` in the sidebar.
- **Live Dispatch ETA Simulator:** Interactive sliders and dropdowns for route distance, traffic congestion, weather conditions, courier ratings, and SLA threshold with a real-time late-delivery risk gauge.
- **Model Benchmarks & Residual Audit:** Side-by-side comparison of Linear Regression, Ridge (L2), Lasso (L1), Polynomial Ridge (Degree 2), and Polynomial Lasso (Degree 2) with RMSE/MAE/R² metrics and residual scatter diagnostics.
- **Batch `test.csv` Scoring:** Upload your `test.csv` to score every shipment and download `submission.csv` with one click.
