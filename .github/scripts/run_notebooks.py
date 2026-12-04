"""Execute every notebook in its own folder and fail if any of them errors.

Notebooks listed in SKIP cannot run unattended; each says why.
"""
import glob
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

SKIP = {
    # BX-Books.csv (Book-Crossing dataset) is not in the repo and needs a Kaggle login.
    "day15 - working with csv files/working-with-csv.ipynb",
    # Scrapes 1,000 live pages of ambitionbox.com, which now blocks scripts and changed its markup.
    "day18-pandas-dataframe-using-web-scraping/day18.ipynb",
    # ydata-profiling's dependency chain calls numba.generated_jit, removed in numba 0.59;
    # older numba does not support NumPy 2 / Python 3.12.
    "day22-pandas-profiling/day22.ipynb",
}

failed = []
paths = sorted(p.replace(os.sep, "/") for p in glob.glob("**/*.ipynb", recursive=True))
for path in paths:
    if path in SKIP:
        print(f"SKIP {path}")
        continue
    start = time.time()
    try:
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": os.path.dirname(path) or "."}}).execute()
        print(f"PASS {round(time.time() - start)}s {path}", flush=True)
    except Exception as exc:  # report every failure, then fail the job
        lines = [l for l in str(exc).splitlines() if l.strip()]
        print(f"FAIL {path}: {lines[-1][:200] if lines else exc}", flush=True)
        failed.append(path)

ran = len(paths) - len(SKIP)
print(f"RESULT {ran - len(failed)}/{ran} passed, {len(SKIP)} skipped")
sys.exit(1 if failed else 0)
