"""Run every clustering scenario plus representative or all embedding scenarios."""
import argparse
from pathlib import Path
from data.generate_phase_iv import SCENARIOS
from unsupervised_learning.clustering.run import main as clustering
from unsupervised_learning.dimensionality_reduction.run import main as embeddings


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-embeddings",action="store_true",
                   help="Run all applicable embedding methods on all ten fixtures (more time/disk)")
    p.add_argument("--no-umap",action="store_true")
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iv/suite"))
    args=p.parse_args(argv)
    for scenario in SCENARIOS:
        # Explicit illustrative counts, not chosen by reading reference data.
        k=2 if scenario in ("moons","circles") else 3
        clustering(["--scenario",scenario,"--k",str(k),"--output-dir",str(args.output_dir/"clustering")])
    chosen=SCENARIOS if args.all_embeddings else ("high_dimensional","nonnegative_counts","swiss_roll")
    for scenario in chosen:
        cmd=["--scenario",scenario,"--output-dir",str(args.output_dir/"embeddings")]
        if args.no_umap: cmd.append("--no-umap")
        embeddings(cmd)


if __name__=="__main__":
    main()
