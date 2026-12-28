"""Validate tracked Markdown paths, source syntax, phase coverage and fixture identity."""

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote


def main():
    paths = [
        Path(s)
        for s in subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    ]
    tracked = set(paths)
    version = Path("VERSION").read_text().strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert f"v{version}" in Path("RELEASE.md").read_text()
    errors = []
    count = 0
    for path in paths:
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
        if path.suffix != ".md":
            continue
        content = path.read_text(encoding="utf8")
        for dest in re.findall(r"\]\(([^)]+)\)", content):
            if "://" in dest:
                continue
            target, _, fragment = dest.partition("#")
            relative = Path(subprocess_path(path, target)) if target else path
            count += 1
            if relative not in tracked and not any(
                relative in p.parents for p in paths
            ):
                errors.append((path, dest))
            elif fragment and relative.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", relative.read_text(), re.MULTILINE)
                slugs = [
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                    for h in headings
                ]
                if fragment not in slugs:
                    errors.append((path, dest))
    assert not errors, errors
    phases = Path("docs/release-guide.md").read_text()
    assert re.findall(r"^\| (\d+) \|", phases, re.MULTILINE) == [
        str(i) for i in range(1, 21)
    ]
    fixtures = {}
    for p in sorted(tracked):
        if p.suffix == ".csv" and "synthetic" in p.parts:
            with p.open(newline="", encoding="utf8") as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = 0
                for row in reader:
                    assert len(row) == len(header), p
                    rows += 1
            assert rows and len(set(header)) == len(header)
            fixtures[str(p)] = {
                "rows": rows,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    assert fixtures == json.loads(Path("docs/fixtures.json").read_text()), (
        "Review changed fixture bytes or row counts"
    )
    print(
        f"v{version}: {len(fixtures)} datasets, {count} local links, {sum(p.suffix == '.py' for p in paths)} Python files"
    )


def subprocess_path(path, target):
    import os

    return os.path.normpath(path.parent / unquote(target))


if __name__ == "__main__":
    main()
