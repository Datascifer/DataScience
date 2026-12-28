select *, x0*x1 as interaction from {{ source('staging','observations') }}
