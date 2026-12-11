select
    cast(t.Date as date) as sales_date,
    cast(t.Store as integer) as store_id,
    cast(coalesce(t.Sales, 0.0) as double) as target_sales,
    cast(coalesce(t.Customers, 0) as integer) as customers,
    cast(coalesce(t.Promo, 0) as integer) as on_promotion,
    cast(coalesce(t.Open, 1) as integer) as is_open,
    case when cast(t.StateHoliday as varchar) != '0' then 1 else 0 end as is_state_holiday,
    cast(coalesce(t.SchoolHoliday, 0) as integer) as is_school_holiday,
    cast(s.StoreType as varchar) as store_type,
    cast(s.Assortment as varchar) as assortment,
    cast(coalesce(s.CompetitionDistance, -1) as double) as competition_distance,
    cast(coalesce(s.Promo2, 0) as integer) as has_promo2,
    cast(extract(dow from cast(t.Date as date)) as integer) as day_of_week,
    cast(extract(month from cast(t.Date as date)) as integer) as month_of_year,
    sin(2 * pi() * extract(dow from cast(t.Date as date)) / 7.0) as dow_sin,
    cos(2 * pi() * extract(dow from cast(t.Date as date)) / 7.0) as dow_cos,
    case when extract(day from cast(t.Date as date)) in (1, 2, 15, 16) then 1 else 0 end as is_payday_window
from {{ source('raw', 'train') }} as t
left join {{ source('raw', 'store') }} as s
    on t.Store = s.Store
