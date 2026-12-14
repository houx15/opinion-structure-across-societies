"""robustness.unique_accounts.count_tables on synthetic score tables (Task 3)."""
import numpy as np
import pandas as pd

from robustness.unique_accounts import count_tables


def test_union_years_and_topics():
    t1 = pd.DataFrame({"2020": [1.0, np.nan, 0.5], "2021": [np.nan, 1.0, 0.2]}, index=[1, 2, 3])
    t2 = pd.DataFrame({"2020": [0.1, np.nan], "2021": [np.nan, 0.3]}, index=[3, 4])
    r = count_tables({"a": t1, "b": t2})
    assert r["distinct_accounts"] == 4
    assert r["per_topic"] == {"a": 3, "b": 2}
    assert r["accounts_per_year"] == {"2020": 2, "2021": 3}       # 2020: {1, 3}; 2021: {2, 3, 4}
    assert r["accounts_in_2plus_years"] == 1                       # account 3
    assert r["years_with_all_topics"] == ["2020", "2021"] and r["sum_over_years"] == 5
