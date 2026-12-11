{{ config(materialized='table') }}

with base as (
    select
        sales_date,
        store_id,
        target_sales,
        on_promotion,
        is_open,
        is_state_holiday,
        is_school_holiday,
        store_type,
        assortment,
        competition_distance,
        has_promo2,
        day_of_week,
        month_of_year,
        dow_sin,
        dow_cos,
        is_payday_window
    from {{ ref('stg_daily_sales') }}
),
windowed_features as (
    select
        *,
        -- Point-in-time safe lags: 35d = 28d forecast horizon + 7d reporting buffer
        lag(target_sales, 35) over (
            partition by store_id
            order by sales_date
        ) as sales_lag_35,
        lag(target_sales, 42) over (
            partition by store_id
            order by sales_date
        ) as sales_lag_42,

        -- Rolling statistics strictly ending 35 rows before target_date
        avg(target_sales) over (
            partition by store_id
            order by sales_date
            rows between 41 preceding and 35 preceding
        ) as rolling_mean_7d_lag35,
        avg(target_sales) over (
            partition by store_id
            order by sales_date
            rows between 62 preceding and 35 preceding
        ) as rolling_mean_28d_lag35,
        coalesce(
            stddev_samp(target_sales) over (
                partition by store_id
                order by sales_date
                rows between 62 preceding and 35 preceding
            ),
            0.0
        ) as rolling_std_28d_lag35,
        sum(on_promotion) over (
            partition by store_id
            order by sales_date
            rows between 48 preceding and 35 preceding
        ) as promo_days_last_14d_lag35
    from base
)
select *
from windowed_features
where sales_lag_42 is not null
