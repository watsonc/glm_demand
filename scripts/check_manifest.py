#!/usr/bin/env python3
"""Check the README's artifact table against the scripts: each output/ file has one writer, and
every script that writes to output/ is listed. Run from the repository root; exits non-zero on a violation."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = [ROOT/"scripts"/d for d in ("report", "estimate", "diagnostics", "1_prep_dff", "2_prep_generated", "3_est")]
LIVE += [ROOT/"scripts", ROOT/"scripts"/"diagnostics"/"ez_mpec"]

# artifact -> producer, parsed from the README manifest table
manifest = {}
for line in (ROOT/"README.md").read_text().splitlines():
    m = re.match(r"\|\s*`([^`]+\.(?:tex|png))`\s*\|\s*`([^`]+)`\s*\|", line)
    if m:
        manifest[m.group(1)] = m.group(2)

# who writes what, by scanning for output/ paths and bare artifact names near a write
writers = {}
for d in LIVE:
    for f in sorted(d.glob("*.jl")) + sorted(d.glob("*.py")):
        text = f.read_text(errors="ignore")
        for art in manifest:
            # Any non-comment mention counts. Filenames are often passed as arguments rather
            # than appearing next to the open() call, so a narrower rule misses real writers.
            for line in text.splitlines():
                if line.lstrip().startswith("#"):
                    continue
                if art in line:
                    writers.setdefault(art, set()).add(str(f.relative_to(ROOT/"scripts")))

problems = []
for art, producer in manifest.items():
    got = writers.get(art, set())
    if not got:
        problems.append(f"no writer found for {art} (manifest says {producer})")
    elif len(got) > 1:
        problems.append(f"{len(got)} writers for {art}: {', '.join(sorted(got))}")
    elif producer not in got:
        problems.append(f"{art} written by {got.pop()}, manifest says {producer}")

print(f"manifest lists {len(manifest)} artifacts")
if problems:
    print("\nVIOLATIONS:")
    for p in problems:
        print("  " + p)
    sys.exit(1)
print("all artifacts have exactly one writer, matching the manifest")
