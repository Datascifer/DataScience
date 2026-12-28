SELECT label, response, x0*x1 AS interaction FROM staging.observations QUALIFY ROW_NUMBER() OVER (PARTITION BY label ORDER BY response DESC,x0,x1)=1;
