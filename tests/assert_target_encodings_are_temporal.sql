-- Verify the grouped windows independently. Staging casts event times to TIMESTAMP,
-- so a one-microsecond cutoff excludes the entire current timestamp.

{% set encodings = [
    ('category_risk', 'category'),
    ('state_risk', 'state'),
    ('merchant_risk', 'merchant')
] %}
{% set smoothing = 20 %}

WITH source AS (
    SELECT
        *,
        SUM(is_fraud) OVER earlier AS global_fraud_prior,
        COUNT(*) OVER earlier AS global_count_prior
    FROM {{ ref('stg_transactions_train') }}
    WINDOW earlier AS (
        ORDER BY trans_date_trans_time
        RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 MICROSECOND' PRECEDING
    )
),

{% for name, key_col in encodings %}
{{ name }}_expected AS (
    SELECT
        trans_num,
        (
            COALESCE(SUM(is_fraud) OVER earlier, 0.0)
            + {{ smoothing }} * COALESCE(
                global_fraud_prior / NULLIF(global_count_prior, 0),
                CAST({{ var('target_encoding_cold_start_prior', 0.005) }} AS DOUBLE)
            )
        ) / (COUNT(*) OVER earlier + {{ smoothing }}) AS expected_value
    FROM source
    WINDOW earlier AS (
        PARTITION BY {{ key_col }}
        ORDER BY trans_date_trans_time
        RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 MICROSECOND' PRECEDING
    )
){% if not loop.last %},{% endif %}
{% endfor %},

violations AS (
    {% for name, key_col in encodings %}
    SELECT
        '{{ name }}' AS feature,
        f.trans_num,
        f.{{ name }} AS actual_value,
        e.expected_value
    FROM {{ ref('fct_fraud_features') }} f
    JOIN {{ name }}_expected e USING (trans_num)
    WHERE f.dataset_split = 'train'
      AND (f.{{ name }} IS NULL OR ABS(f.{{ name }} - e.expected_value) > 1e-10)
    {% if not loop.last %}UNION ALL{% endif %}
    {% endfor %}
)

SELECT * FROM violations
