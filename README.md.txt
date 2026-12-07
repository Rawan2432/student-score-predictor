# Student Exam Score Prediction

A regression model that predicts a student's final exam score from study habits and background factors, plus a small web app that serves it.

This is a learning project: one dataset taken from raw CSV to a trained model to a working app. The notebook is the source of truth. Every cleaning decision, the feature choice and the model comparison are there, with the reasoning written next to the code.

## What it does

- Predicts `Exam_Score` (0-100) from 13 inputs: attendance, weekly study hours, previous score, access to resources, parental involvement, tutoring sessions, parental education, peer influence, distance from home, motivation, teacher quality, extracurricular activities, internet access.
- Shows which inputs pushed a prediction up or down, in points.
- What-if mode: change one input and see the new prediction.
- Batch mode: score a cohort and get the class average, pass rate and grade distribution.

## Data

`Dataset_J7.csv` is the working copy of the public Kaggle dataset **Student Performance Factors** (CC0 public domain), 6,607 rows and 20 columns.

Cleaning in the notebook:

- 1 row with `Exam_Score > 100` dropped (a score above 100 is not possible).
- No duplicate rows.
- 235 missing values across three categorical columns (`Teacher_Quality`, `Parental_Education_Level`, `Distance_from_Home`), filled with the column mode.
- Text columns mapped to ordered integers (Low < Medium < High, No < Yes, Near < Moderate < Far, and so on). No one-hot encoding: every categorical column here has a natural order.

## Features

13 of the 19 columns are used. Six are dropped, for two different reasons:

| Column | Why it is out |
| --- | --- |
| `Family_Income` | Sensitive attribute, excluded by choice, not by correlation |
| `Learning_Disabilities` | Sensitive attribute, excluded by choice, not by correlation |
| `Sleep_Hours` | Correlation with the target below 0.05 (r = -0.016) |
| `Physical_Activity` | Correlation below 0.05 (r = 0.028) |
| `School_Type` | Correlation below 0.05 (r = 0.010) |
| `Gender` | Correlation below 0.05 (r = 0.000) |

The full correlation table with the keep/remove decision is printed in the notebook.

## Models compared

Five models, same split, default settings. Test set is 20% (1,322 students), `random_state=20`, split before any fitting so the test set stays untouched until the end.

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| **Linear Regression** | **0.598** | **1.516** | **0.829** |
| SVR (RBF, C=0.8) | 0.697 | 1.611 | 0.808 |
| Random Forest (300 trees, depth 10) | 1.120 | 1.964 | 0.714 |
| KNN (k=20) | 1.326 | 2.134 | 0.662 |
| Decision Tree (depth 7) | 1.573 | 2.389 | 0.577 |

Linear regression won on every metric, so it is the final model: `StandardScaler` + `LinearRegression` in one scikit-learn `Pipeline`. The two tree models do worse, which says the relationship between these features and the score is close to linear. Predictions are clipped to 0-100.

The error is small because the signal is strong and almost linear in this dataset: MAE 0.6 points against a target that runs from 55 to 100 with a standard deviation of 3.9. That is a property of this data, not a claim about real students (see Limits).

## What drives the score

Standardized coefficients, i.e. points of exam score per one standard deviation of the feature:

| Feature | Points per 1 std |
| --- | --- |
| Attendance | +2.28 |
| Hours_Studied | +1.74 |
| Access_to_Resources | +0.73 |
| Previous_Scores | +0.68 |
| Parental_Involvement | +0.68 |
| Tutoring_Sessions | +0.59 |
| Peer_Influence | +0.39 |
| Parental_Education_Level | +0.38 |
| Motivation_Level | +0.37 |
| Distance_from_Home | -0.32 |
| Teacher_Quality | +0.31 |
| Extracurricular_Activities | +0.28 |
| Internet_Access | +0.25 |

These are associations in the data, not causes. Attendance and study hours move with the score here; this dataset cannot say that raising them raises the score.

## Repo layout

```
student-score-predictor/
├── README.md
├── Dataset_J7.csv                     # data
├── student_exam_score_model.ipynb     # cleaning, feature selection, model comparison, save
└── student_score_web/
    ├── backend/                       # FastAPI service around the trained model
    │   ├── app/
    │   │   ├── main.py                # routes
    │   │   ├── model_service.py       # prediction, factor attribution, what-if
    │   │   ├── schemas.py             # request and response models
    │   │   └── student_score_model.pkl
    │   ├── feature_schema.json        # coefficients, means, stds, input ranges
    │   ├── requirements.txt
    │   └── run.py
    └── frontend/                      # Next.js 14 app
        └── src/
            ├── app/                   # dashboard, batch page, analytics page
            ├── components/
            ├── lib/                   # API client and an in-browser copy of the model
            └── types/
```

## Running it

### Notebook

```bash
pip install pandas numpy scikit-learn matplotlib joblib
jupyter notebook student_exam_score_model.ipynb
```

Run all cells. It reads `Dataset_J7.csv` from the same folder and writes `student_score_model.pkl`.

### API

```bash
cd student_score_web/backend
pip install -r requirements.txt
python run.py
```

Runs on `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Service status and whether the model artifact loaded |
| `GET /schema` | The feature schema: coefficients, means, stds, allowed values |
| `POST /api/predict` | Score one student, with per-feature points |
| `POST /api/predict/batch` | Score up to 1,000 students, with a summary |
| `POST /api/simulate` | What-if: change inputs, get the new score and the delta |
| `GET /api/model-info` | Algorithm, metrics, feature weights |
| `GET /api/benchmarks` | Cohort reference distribution |

Example:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Attendance":88,"Hours_Studied":24,"Previous_Scores":82,"Access_to_Resources":"High",
       "Parental_Involvement":"Medium","Tutoring_Sessions":2,"Parental_Education_Level":"College",
       "Peer_Influence":"Positive","Distance_from_Home":"Near","Motivation_Level":"High",
       "Teacher_Quality":"High","Extracurricular_Activities":"Yes","Internet_Access":"Yes"}'
```

### Web app

```bash
cd student_score_web/frontend
npm install
npm run dev
```

Runs on `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` (for example `http://localhost:8000`) to use the FastAPI service. If the API is not reachable, the app falls back to the same coefficients running in the browser, so the dashboard still works.

## Limits

- One public dataset, 6,607 rows, no school or class ID. The split is a random 80/20, so rows from the same class could land on both sides. A grouped split would be the right call with real school data.
- The data is not a real student cohort. The numbers describe this file, not students in general.
- Ordinal encoding assumes equal spacing between Low, Medium and High. A linear model on 3 levels cannot capture a curve between them.
- No hyperparameter search: the models were compared at sensible defaults, and the simplest one won, so there was nothing to tune.

## Next

- Grouped split and a proper cross-validation loop.
- A small Streamlit or Gradio version that runs the notebook's model directly, no API needed.
- Try the same pipeline on a real, anonymised school dataset if one becomes available.
