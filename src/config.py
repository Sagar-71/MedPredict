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

# --- Decisions made with the user after Phase 1 profiling (see RESULTS.md / commit log) ---
#
# 1. Target binarized: 0 stays 0 (no disease), 1-4 collapse to 1 (disease present).
#    Forced in part by Hungarian (294 rows) never recording severity levels 2-4.
# 2. 'ca' (66.4% missing) and 'thal' (52.8% missing) dropped entirely: missingness is
#    structural-by-site (near-absent outside Cleveland), not random, so imputing them
#    would let the model implicitly learn site identity rather than physiology.
# 3. 'slope' (33.6% missing) kept, to be imputed inside the preprocessing Pipeline
#    (fit on training folds only) -- 66% coverage is workable, unlike ca/thal.
# 4. Exact duplicate rows (2 pairs, identical across all 14 columns) dropped, keeping
#    the first occurrence, before the train/test split.
# 5. 'chol'==0 and 'trestbps'==0 treated as missing (NaN), not real measurements --
#    a serum cholesterol or resting blood pressure of exactly 0 is not physiologically
#    possible in a living patient. Found during Phase 9 (172/918 rows for chol, 100%
#    of Switzerland + 24.5% of VA Long Beach; 1/918 for trestbps), missed by the
#    Phase 1 missingness check because it only looked for NaN/'?', not implausible
#    zero placeholders. This is the same category of quirk the project brief warned
#    about upfront ("missing values encoded as ... zeros") -- caught late, fixed
#    before shipping rather than left in. Values become NaN and flow through the
#    existing median-imputation path in preprocessing.py's ColumnTransformer, same
#    as any other missing numeric value.
DROPPED_COLUMNS = ["ca", "thal"]
ZERO_AS_MISSING_COLUMNS = ["chol", "trestbps"]
RAW_TARGET_COLUMN = "num"
BINARY_TARGET_COLUMN = "target"
# 'site' is retained in train/test CSVs for provenance and the missingness/quirk
# narrative, but excluded from the feature set the model actually trains on: a
# deployed model wouldn't know the originating hospital, and site is confounded
# with missingness patterns in the columns we kept.
NON_FEATURE_COLUMNS = ["site"]
FEATURE_COLUMNS = [
    c for c in COLUMN_NAMES if c not in DROPPED_COLUMNS and c != RAW_TARGET_COLUMN
]

TEST_SIZE = 0.2
TRAIN_CSV = DATA_PROCESSED_DIR / "train.csv"
TEST_CSV = DATA_PROCESSED_DIR / "test.csv"

# Column roles for preprocessing.py's ColumnTransformer.
NUMERIC_CONTINUOUS_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY_COLUMNS = ["sex", "fbs", "exang"]
NOMINAL_CATEGORICAL_COLUMNS = ["cp", "restecg", "slope"]

# Nested CV settings shared by every model (Phase 3 baseline and Phase 4 comparison),
# so the baseline gets the same tuning budget as everything that has to beat it.
OUTER_CV_SPLITS = 5
OUTER_CV_REPEATS = 10
INNER_CV_SPLITS = 5
CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

# MLflow tracking store. mlflow>=3.x puts the plain filesystem store ("./mlruns" as a
# tracking URI) into maintenance mode and raises unless MLFLOW_ALLOW_FILE_STORE=1 --
# a sqlite DB is what mlflow itself recommends, and it's still fully local/serverless.
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_EXPERIMENT_NAME = "medpredict-heart-disease"

# Bumped manually when the modeling approach changes (feature set, model class, or
# the fix in Phase 9 to chol/trestbps encoded as zero -- this is v1 of the corrected
# pipeline). Returned by the API alongside every prediction.
MODEL_VERSION = "1.0.0"

# API request-schema bounds: a light clinical buffer around the real observed
# training-data range (see RESULTS.md's data quality section for the actual min/max),
# not the exact training range, since strictly rejecting anything outside the 734
# training rows would be too narrow to be a usable clinical API. The model was only
# validated within roughly the training distribution, so predictions near these
# boundaries should be treated with more caution -- noted in the API's docstring.
FEATURE_BOUNDS = {
    "age": (18, 100),
    "trestbps": (70, 220),
    "chol": (80, 650),
    "thalach": (60, 220),
    "oldpeak": (-3.0, 7.0),
}
