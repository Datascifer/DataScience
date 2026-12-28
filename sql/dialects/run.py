"""Native DuckDB and optional PostgreSQL tests, plus PostgreSQL/Snowflake translation parity.

No Snowflake connection or credentials are accepted. Translation is NOT native
warehouse execution. The optional PostgreSQL DSN is for an isolated test DB.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import duckdb
import sqlglot
from sqlglot import exp
from time_series.common import load_data

DIR=Path(__file__).resolve().parent
DIALECTS=("duckdb","postgres","snowflake")


def statements(dialect):
    if dialect not in DIALECTS:raise ValueError("Unsupported dialect")
    s=(DIR/f"{dialect}.sql").read_text()
    matches=list(re.finditer(r"^-- name: ([a-z0-9_]+)\s*$",s,re.MULTILINE))
    result={m.group(1):s[m.end():matches[i+1].start() if i+1<len(matches) else len(s)].strip()
            for i,m in enumerate(matches)}
    for name,query in result.items():
        trees=sqlglot.parse(query,read=dialect)
        if len(trees)!=1 or not isinstance(trees[0],exp.Query):raise ValueError(f"{name}: expected one query")
        if any(trees[0].find_all(exp.DDL,exp.DML)):raise ValueError("Only SELECT queries")
    return result


def equivalent(a,b):
    if len(a)!=len(b) or [c.lower() for c in a.columns]!=[c.lower() for c in b.columns]:
        raise AssertionError("Result schema mismatch")
    for x,y in zip(a.columns,b.columns):
        if pd.api.types.is_numeric_dtype(a[x]) and pd.api.types.is_numeric_dtype(b[y]):
            np.testing.assert_allclose(a[x].to_numpy(dtype=float),b[y].to_numpy(dtype=float),rtol=1e-8,atol=1e-8,equal_nan=True)
        else:
            pd.testing.assert_series_equal(a[x].astype(str),b[y].astype(str),check_names=False)


def verify(frame,postgres_dsn=None):
    data=pd.DataFrame({"ts":frame.timestamp.dt.date,"target":frame.target})
    rows=[];results={}
    with duckdb.connect(":memory:") as con:
        con.register("source_df",data)
        con.execute("CREATE TABLE observations AS SELECT CAST(ts AS DATE) AS ts, target FROM source_df")
        for dialect in DIALECTS:
            for name,query in statements(dialect).items():
                mode="native_duckdb" if dialect=="duckdb" else "translated_to_duckdb"
                sql=query if dialect=="duckdb" else sqlglot.transpile(query,read=dialect,write="duckdb",unsupported_level=sqlglot.ErrorLevel.RAISE)[0]
                table=con.execute(sql).fetchdf()
                if dialect=="duckdb":results[name]=table
                else:equivalent(results[name],table)
                rows.append(dict(dialect=dialect,query=name,mode=mode,rows=len(table),status="pass"))
    if postgres_dsn:
        import psycopg
        # Temporary table and transaction rollback: no persistent schema or production changes.
        with psycopg.connect(postgres_dsn) as con:
            try:
                with con.cursor() as cur:
                    cur.execute("CREATE TEMP TABLE observations (ts DATE, target DOUBLE PRECISION) ON COMMIT DROP")
                    cur.executemany("INSERT INTO observations VALUES (%s,%s)",list(data.itertuples(index=False,name=None)))
                    for name,query in statements("postgres").items():
                        cur.execute(query)
                        table=pd.DataFrame(cur.fetchall(),columns=[x.name for x in cur.description])
                        # Normalize dates for DuckDB's datetime64 output.
                        for col in table:
                            if col in ("ts","month","week_ahead"):table[col]=pd.to_datetime(table[col])
                        equivalent(results[name],table)
                        rows.append(dict(dialect="postgres",query=name,mode="native_postgres",rows=len(table),status="pass"))
            finally:con.rollback()
    return pd.DataFrame(rows),results


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,default=Path("outputs/sql_dialects"))
    p.add_argument("--postgres-from-env",action="store_true",help="Use TEST_POSTGRES_DSN for a disposable test DB")
    a=p.parse_args(argv);dsn=None
    if a.postgres_from_env:
        import os
        dsn=os.environ["TEST_POSTGRES_DSN"]
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    status,results=verify(load_data("trend_seasonal"),dsn)
    status.to_csv(out/"dialect_validation.csv",index=False)
    for name,table in results.items():table.to_csv(out/f"{name}.csv",index=False)
    print(status.to_string(index=False))


if __name__=="__main__":main()
