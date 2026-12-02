"""Downloads csv/json/log outputs of every finished revision kernel
(kernels/rev/state.json status "complete") into kernels/rev/_out/<slug>/.
Kernels already fetched (marker file) are skipped. Runs known to be invalid
are moved to kernels/rev/_out/_invalid/ so analyze_revision.py never reads
them. KAGGLE_CONFIG_DIR is set per command; credentials are never printed."""
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REV = os.path.join(HERE, "rev")
OUT = os.path.join(REV, "_out")
MARKER = ".fetched"

# ch-*: source model collapsed to one class (validation slice was the tail of one
# hurricane, lr 1e-3, no class weights); superseded by cx-*.
INVALID_SLUG_PREFIXES = ("ch-",)
# hr-s44's proposed-model jobs ran before the LeakyReLU bottleneck fix; superseded by hrx-s44.
INVALID_JOBS = {("hr-s44", "harvey_random_geo_s44"), ("hr-s44", "harvey_random_nogeo_s44")}
# frs-*: per-seed copies of fr, pushed in case fr's account ran out of quota; fr completed, so these are
# kept as replicates in _out/_replicates (outside analyze_revision.py's search depth).
REPLICATE_SLUG_PREFIXES = ("frs-",)


def fetch(slug, account):
    d = os.path.join(OUT, slug)
    if os.path.exists(os.path.join(d, MARKER)) or os.path.exists(os.path.join(OUT, "_replicates", slug, MARKER)):
        return slug, "cached"
    os.makedirs(d, exist_ok=True)
    env = {**os.environ, "KAGGLE_CONFIG_DIR": os.path.join(REPO, f".kaggle_accounts_tmp_{account}"),
           "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(["kaggle", "kernels", "output", f"{account}/rev-{slug}", "-p", d,
                        "--file-pattern", r".*\.(csv|json|log)$"], capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace", timeout=1800)
    if p.returncode != 0:
        return slug, f"FAILED: {(p.stdout + p.stderr)[-200:]}"
    open(os.path.join(d, MARKER), "w").close()
    return slug, "fetched"


def quarantine():
    inv, rep = os.path.join(OUT, "_invalid"), os.path.join(OUT, "_replicates")
    for slug in os.listdir(OUT):
        for prefixes, dst in ((INVALID_SLUG_PREFIXES, inv), (REPLICATE_SLUG_PREFIXES, rep)):
            if slug.startswith(prefixes):
                os.makedirs(dst, exist_ok=True)
                shutil.move(os.path.join(OUT, slug), os.path.join(dst, slug))
    for slug, job in INVALID_JOBS:
        src = os.path.join(OUT, slug, job)
        if os.path.isdir(src):
            os.makedirs(os.path.join(inv, slug), exist_ok=True)
            shutil.move(src, os.path.join(inv, slug, job))


def main():
    state = json.load(open(os.path.join(REV, "state.json"), encoding="utf-8"))
    todo = [(s, v["account"]) for s, v in state.items()
            if v["status"] == "complete" and not s.startswith(INVALID_SLUG_PREFIXES)]
    with ThreadPoolExecutor(6) as ex:
        for slug, msg in ex.map(lambda a: fetch(*a), todo):
            if msg != "cached":
                print(f"{slug}: {msg}")
    quarantine()
    print(f"{len(todo)} finished kernels available in {OUT}")


if __name__ == "__main__":
    main()
