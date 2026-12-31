"""Fast regression checks for temporal SQL contracts before a full dbt build."""

from pathlib import Path

import duckdb
import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined


ROOT = Path(__file__).resolve().parents[2]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8").lower()


def test_target_encoding_uses_prior_rows_not_random_folds():
    feature_sql = source("models/intermediate/int_feature_engineering.sql")
    macro_sql = source("macros/temporal_target_encoding.sql")
    assert "hash(" not in feature_sql
    assert "enc_fold" not in feature_sql
    assert "target_encoding_cold_start_prior" in macro_sql


def test_label_mutation_cannot_change_same_timestamp_encodings():
    """Exercise both the actual feature SQL and the independent dbt check."""
    env = Environment(loader=FileSystemLoader(ROOT), undefined=StrictUndefined)
    env.globals.update(ref=lambda name: name, var=lambda name, default: default)
    macro = env.get_template("macros/temporal_target_encoding.sql").module
    model = env.get_template("models/intermediate/int_feature_engineering.sql").render(
        temporal_encoding_cte=macro.temporal_encoding_cte
    )
    check = env.get_template("tests/assert_target_encodings_are_temporal.sql").render()
    with duckdb.connect() as con:
        # b shares a's level, c depends only on the global prior, d arrives 1 µs later.
        con.execute("""
            CREATE TABLE stg_transactions_train AS
            SELECT trans_num, TIMESTAMP '2020-01-01' + us * INTERVAL '1 MICROSECOND'
                       AS trans_date_trans_time,
                   k AS category, k AS state, k AS merchant, 0 AS is_fraud,
                   1 AS row_id, 1 AS cc_num, 10 AS amt, '' AS first, '' AS last,
                   '' AS gender, '' AS street, '' AS city, 0 AS zip, 0 AS lat,
                   0 AS long, 0 AS city_pop, '' AS job, '' AS dob, 0 AS unix_time,
                   0 AS merch_lat, 0 AS merch_long, 0 AS hour, 0 AS day_of_week, 1 AS night
            FROM (VALUES ('initial', 0, 'A'), ('a', 1, 'A'), ('b', 1, 'A'),
                         ('c', 1, 'B'), ('d', 2, 'A')) t(trans_num, us, k)
        """)
        con.execute("CREATE VIEW stg_transactions_test AS SELECT * FROM stg_transactions_train LIMIT 0")

        def rebuild():
            con.execute("CREATE OR REPLACE TABLE fct_fraud_features AS " + model)
            assert con.execute(check).fetchall() == []
            return con.execute("""
                SELECT category_risk, state_risk, merchant_risk FROM fct_fraud_features
                ORDER BY trans_date_trans_time, trans_num
            """).fetchall()

        before = rebuild()
        con.execute("UPDATE stg_transactions_train SET is_fraud = 1 WHERE trans_num = 'a'")
        # Only d's stored risks should now be stale.
        assert [row[1] for row in con.execute(check).fetchall()] == ["d"] * 3
        after = rebuild()

    assert before[0] == pytest.approx((0.005,) * 3)
    assert before[1:] == [(0.0,) * 3] * 4
    assert after[:-1] == before[:-1]
    assert after[-1] == pytest.approx(((1 + 20 * 0.25) / (3 + 20),) * 3)


def test_card_statistics_exclude_current_and_future_rows():
    feature_sql = source("models/intermediate/int_feature_engineering.sql")
    assert feature_sql.count("interval '90 days' preceding") == 3
    assert feature_sql.count("interval '1 microsecond' preceding") == 3
    assert "card_rates" not in feature_sql
    assert "card_txn_cnt < 5" in feature_sql


def test_velocity_window_ends_before_current_timestamp():
    velocity_sql = source("models/intermediate/int_velocity_features.sql")
    assert velocity_sql.count("interval '1 microsecond' preceding") == 2
    assert "and current row" not in velocity_sql


def test_mart_has_prospectively_locked_evaluation_role():
    mart_sql = source("models/marts/fct_fraud_features.sql")
    assert "development_holdout" in mart_sql
    assert "locked_evaluation" in mart_sql
