"""Run read-only SQL shortcut templates against a locally generated SQLite database."""
import argparse
from pathlib import Path
import re
import sqlite3
import numpy as np
import pandas as pd
from data.generate_complex import Config,generate

SQL_PATH=Path(__file__).with_name("shortcuts.sql")


def statements():
    source=SQL_PATH.read_text()
    matches=list(re.finditer(r"^-- name: ([a-z_]+)\s*$",source,re.MULTILINE))
    return {m.group(1):source[m.end():matches[i+1].start() if i+1<len(matches) else len(source)].strip()
            for i,m in enumerate(matches)}


def run(out,seed=44,n=400,min_target=0.,min_rows=3,group_id=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frame=generate(Config(n=n,seed=seed,groups=min(20,n)))
    frame.insert(0,"row_id",np.arange(len(frame)))
    groups=pd.DataFrame({"group_id":sorted(frame.group_id.unique())})
    groups["segment"]=np.where(groups.group_id%2==0,"A","B")
    # An unmatched reference row demonstrates LEFT JOIN behavior.
    groups.loc[len(groups)]=[int(groups.group_id.max()+1),"unmatched"]
    params=dict(min_target=min_target,min_rows=min_rows,group_id=group_id)
    # Only use a new in-memory database each time; never modify external or user databases.
    con=sqlite3.connect(":memory:")
    try:
        frame.to_sql("observations",con,index=False,if_exists="fail")
        groups.to_sql("groups",con,index=False,if_exists="fail")
        con.execute("CREATE INDEX idx_observation_group_row ON observations(group_id,row_id)")
        con.execute("PRAGMA query_only=ON")
        results={name:pd.read_sql_query(query,con,params=params) for name,query in statements().items()}
        for name,table in results.items(): table.to_csv(out/f"{name}.csv",index=False)
    finally:
        con.close()
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--n",type=int,default=400)
    p.add_argument("--min-target",type=float,default=0.)
    p.add_argument("--min-rows",type=int,default=3)
    p.add_argument("--group-id",type=int,default=0)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/sql_shortcuts"))
    a=p.parse_args()
    print(f"Executed {len(run(a.output_dir,a.seed,a.n,a.min_target,a.min_rows,a.group_id))} SQL examples")
