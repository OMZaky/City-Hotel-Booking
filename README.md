# City Hotel Booking

CSE382 machine learning project using the City Hotel (H2) booking dataset.

The project covers three tasks:

- Regression: predict the average daily rate (`ADR`).
- Classification: predict whether a booking is canceled (`IsCanceled`).
- Clustering: find and describe groups of similar bookings.

Team members:

- Amr Ahmed Hashem 24P0417
- Omar Ayman 24P0267
- Omar Akram 24P0071
- Omar Mohamed Khamis 24P0117
- Omar Mohamed Mahmoud 24P0270

Repo: https://github.com/OMZaky/City-Hotel-Booking.git

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e .
```

## Run

Train all models and save `.joblib` artifacts:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --task all --models all
```

Regenerate figures and app tables:

```powershell
.\.venv\Scripts\python.exe -m hotel_ml.regression.figures
.\.venv\Scripts\python.exe -m hotel_ml.classification.figures
.\.venv\Scripts\python.exe -m hotel_ml.clustering.figures
.\.venv\Scripts\python.exe -m hotel_ml.app_assets
```

Run the Streamlit app:

```powershell
.\.venv\Scripts\streamlit.exe run app/main.py
```

Run tests:

```powershell
.\.venv\Scripts\pytest.exe -q
```
