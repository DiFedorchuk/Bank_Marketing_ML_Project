import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    DAY_OF_WEEK_MAPPING,
    EDUCATION_MAPPING,
    MONTH_MAPPING,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    ORDINAL_COLUMNS,
)


def _build_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def apply_domain_transformations(
    x_train: pd.DataFrame, x_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train_copy = x_train.copy()
    x_test_copy = x_test.copy()

    for frame in (x_train_copy, x_test_copy):
        frame["education"] = frame["education"].map(EDUCATION_MAPPING)
        frame["month"] = frame["month"].map(MONTH_MAPPING)
        frame["day_of_week"] = frame["day_of_week"].map(DAY_OF_WEEK_MAPPING)
        frame["not_contacted_in_prev_campaign"] = (frame["pdays"] == 999).astype(int)

    median_pdays_contacted = x_train_copy.loc[x_train_copy["pdays"] < 999, "pdays"].median()
    x_train_copy["pdays"] = x_train_copy["pdays"].replace(999, median_pdays_contacted)
    x_test_copy["pdays"] = x_test_copy["pdays"].replace(999, median_pdays_contacted)
    return x_train_copy, x_test_copy


def fit_transform_preprocessor(
    x_train: pd.DataFrame, x_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, ColumnTransformer]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS + ORDINAL_COLUMNS),
            ("cat", _build_ohe(), NOMINAL_COLUMNS),
        ]
    )
    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    nominal_feature_names = (
        preprocessor.named_transformers_["cat"].get_feature_names_out(NOMINAL_COLUMNS).tolist()
    )
    feature_names = NUMERIC_COLUMNS + ORDINAL_COLUMNS + nominal_feature_names

    x_train_transformed = pd.DataFrame(
        x_train_processed,
        columns=feature_names,
        index=x_train.index,
    )
    x_test_transformed = pd.DataFrame(
        x_test_processed,
        columns=feature_names,
        index=x_test.index,
    )
    return x_train_transformed, x_test_transformed, preprocessor
