from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_SEED = 42

# UCI Heart Disease (id=45 on archive.ics.uci.edu). ucimlrepo's fetch_ucirepo(id=45)
# only bundles the Cleveland subset (303 rows) despite the dataset abstract mentioning
# 4 sites, so the other 3 sites are pulled directly from the raw "processed.*.data"
# files, which is the only way to reconstruct the full 920-row combined dataset.
UCI_HEART_DISEASE_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
UCI_SITE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va_long_beach": "processed.va.data",
}
# Published in heart-disease.names, section 5 ("Number of Instances").
EXPECTED_SITE_ROW_COUNTS = {
    "cleveland": 303,
    "hungarian": 294,
    "switzerland": 123,
    "va_long_beach": 200,
}
EXPECTED_TOTAL_ROWS = sum(EXPECTED_SITE_ROW_COUNTS.values())  # 920

# The 14 columns used in all published experiments (heart-disease.names, section 7).
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
TARGET_COLUMN = "num"

# Clinical meaning of each column, transcribed from heart-disease.names section 7
# ("Complete attribute documentation"). Value maps only given for coded categoricals.
DATA_DICTIONARY = {
    "age": {"description": "Age in years", "type": "numeric"},
    "sex": {"description": "Sex", "type": "categorical", "values": {1: "male", 0: "female"}},
    "cp": {
        "description": "Chest pain type", "type": "categorical",
        "values": {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"},
    },
    "trestbps": {"description": "Resting blood pressure in mm Hg on admission to hospital", "type": "numeric"},
    "chol": {"description": "Serum cholesterol in mg/dl", "type": "numeric"},
    "fbs": {
        "description": "Fasting blood sugar > 120 mg/dl", "type": "categorical",
        "values": {1: "true", 0: "false"},
    },
    "restecg": {
        "description": "Resting electrocardiographic results", "type": "categorical",
        "values": {
            0: "normal",
            1: "ST-T wave abnormality (T wave inversion and/or ST elevation/depression > 0.05mV)",
            2: "probable or definite left ventricular hypertrophy (Estes' criteria)",
        },
    },
    "thalach": {"description": "Maximum heart rate achieved", "type": "numeric"},
    "exang": {
        "description": "Exercise induced angina", "type": "categorical",
        "values": {1: "yes", 0: "no"},
    },
    "oldpeak": {"description": "ST depression induced by exercise relative to rest", "type": "numeric"},
    "slope": {
        "description": "Slope of the peak exercise ST segment", "type": "categorical",
        "values": {1: "upsloping", 2: "flat", 3: "downsloping"},
    },
    "ca": {"description": "Number of major vessels (0-3) colored by fluoroscopy", "type": "numeric-discrete"},
    "thal": {
        "description": "Thalassemia (nuclear stress test result)", "type": "categorical",
        "values": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
    },
    "num": {
        "description": "Diagnosis of heart disease (angiographic disease status)",
        "type": "target",
        "values": {0: "< 50% diameter narrowing (no disease)", 1: "> 50% in >=1 vessel",
                    2: ">50%, more severe", 3: ">50%, more severe", 4: ">50%, most severe"},
        "note": "Original scale is 0-4. heart-disease.names section 58 documents num as binary "
                "(0 vs 1), but section 10's per-site class distribution table reports 5 levels "
                "(0-4) -- the source documentation is internally inconsistent about this.",
    },
}
