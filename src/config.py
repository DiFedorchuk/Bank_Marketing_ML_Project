from dataclasses import dataclass


EDUCATION_MAPPING = {
    "illiterate": 0,
    "basic.4y": 1,
    "basic.6y": 2,
    "basic.9y": 3,
    "high.school": 4,
    "professional.course": 5,
    "university.degree": 6,
    "unknown": 7,
}

MONTH_MAPPING = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

DAY_OF_WEEK_MAPPING = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5}

NOMINAL_COLUMNS = [
    "job",
    "marital",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
]

NUMERIC_COLUMNS = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "not_contacted_in_prev_campaign",
]

ORDINAL_COLUMNS = ["education", "month", "day_of_week"]


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.2
    random_state: int = 42

