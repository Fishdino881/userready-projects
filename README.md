# Power System Load Type Prediction

## Files
- `Power_System_Load_Type_Prediction.ipynb` — complete end-to-end notebook.
- `load_data.csv` — supplied dataset.
- `requirements.txt` — Python dependencies.

## Run on Windows
Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```

Open `Power_System_Load_Type_Prediction.ipynb` and choose **Kernel → Restart & Run All**.

The notebook parses timestamps, removes duplicate timestamps, recalculates seconds-from-midnight, performs EDA, creates past-only lag/rolling features, uses January–November 2018 for model development, and reserves December 2018 as the final test set.

## Important
The final scores are calculated when the notebook runs. Do not copy estimated scores from another implementation; use the metrics produced by your run.
