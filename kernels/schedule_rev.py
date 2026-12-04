"""Pushes the revision kernels (kernels/rev/<slug>/) per kernels/rev/queue.json,
keeping at most 2 running per account, until every kernel has finished.
State in kernels/rev/state.json (resumable). KAGGLE_CONFIG_DIR is set per
command; credentials are never printed. Run in the background."""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REV = os.path.join(HERE, "rev")
STATE = os.path.join(REV, "state.json")
MAX_RUNNING = 2
POLL_S = 180


def kaggle(account, *args):
    env = {**os.environ, "KAGGLE_CONFIG_DIR": os.path.join(REPO, f".kaggle_accounts_tmp_{account}"),
           "PYTHONIOENCODING": "utf-8"}
    try:
        p = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        return "TIMEOUT"  # matches no status keyword: state unchanged, retried next poll
    return (p.stdout + p.stderr).strip()


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with open(os.path.join(REV, "scheduler.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# User decision 2026-12-01: kernels still waiting in Kaggle's P100 queue at
# 18:30 IST (13:00 UTC) are moved to T4 GPUs. There is no cancel command, so
# the never-started queued kernel is deleted and re-pushed with the T4 shape.
SWITCH_T4_AT = 1796130000  # 2026-12-01T13:00:00Z


def switch_to_t4(account, slug, state):
    meta_path = os.path.join(REV, slug, "kernel-metadata.json")
    meta = json.load(open(meta_path, encoding="utf-8"))
    out = kaggle(account, "kernels", "delete", "-y", f"{account}/rev-{slug}")
    log(f"deleted queued {account}/rev-{slug} for T4 switch: {out[-200:]}")
    meta["machine_shape"] = "NvidiaTeslaT4"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    out = kaggle(account, "kernels", "push", "-p", os.path.join(REV, slug))
    if "successfully pushed" in out:
        state[slug].update({"status": "pushed", "gpu": "T4", "t_pushed": time.time()})
        log(f"re-pushed {account}/rev-{slug} on T4")
        return "pushed"
    log(f"T4 re-push FAILED {account}/rev-{slug}: {out[-300:]}")
    del state[slug]  # let the normal push loop retry it (metadata now has the T4 shape)
    return None


def main():
    state = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    while True:
        queue = json.load(open(os.path.join(REV, "queue.json"), encoding="utf-8"))  # re-read: queue may grow
        nb_path = os.path.join(REV, "not_before.json")
        not_before = json.load(open(nb_path, encoding="utf-8")) if os.path.exists(nb_path) else {}
        af_path = os.path.join(REV, "after.json")  # slug -> slug whose output it reads
        after = json.load(open(af_path, encoding="utf-8")) if os.path.exists(af_path) else {}
        for account, slugs in queue.items():
            running = 0
            for slug in slugs:
                st = state.get(slug, {}).get("status")
                if st in ("pushed", "running", "queued"):
                    out = kaggle(account, "kernels", "status", f"{account}/rev-{slug}")
                    new = ("complete" if "COMPLETE" in out else "error" if "ERROR" in out
                           else "cancelled" if "CANCEL" in out else "queued" if "QUEUED" in out
                           else "running" if "RUNNING" in out else st)
                    if new != st:
                        log(f"{account}/rev-{slug}: {st} -> {new}")
                        state[slug]["status"] = new
                        state[slug]["t_" + new] = time.time()
                    if (new == "queued" and time.time() >= SWITCH_T4_AT and "gpu" not in state[slug]
                            and state[slug]["t_pushed"] < SWITCH_T4_AT):
                        new = switch_to_t4(account, slug, state)
                    if new in ("pushed", "running", "queued"):
                        running += 1
            for slug in slugs:
                if running >= MAX_RUNNING:
                    break
                if slug in state:
                    continue
                if time.time() < not_before.get(slug, 0):
                    continue  # held: later entries may still go
                if after.get(slug) and state.get(after[slug], {}).get("status") != "complete":
                    continue  # needs another kernel's output first
                out = kaggle(account, "kernels", "push", "-p", os.path.join(REV, slug))
                if "successfully pushed" in out:
                    state[slug] = {"status": "pushed", "account": account, "t_pushed": time.time()}
                    running += 1
                    log(f"pushed {account}/rev-{slug}")
                else:
                    log(f"push failed {account}/rev-{slug}: {out[-300:]} (retry next poll)")
                    break
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        total = sum(len(s) for s in queue.values())
        done = [s for s, v in state.items() if v["status"] in ("complete", "error", "cancelled")]
        if len(done) == total:
            log(f"all {total} kernels finished: "
                f"{sum(state[s]['status'] == 'complete' for s in done)} complete, "
                f"errors: {[s for s in done if state[s]['status'] != 'complete']}")
            return
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
