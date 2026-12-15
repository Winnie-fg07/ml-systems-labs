"""Part 1: record the machine and check the controlled conditions BEFORE any measurement.
Run:  python lab09/src/env_check.py   -> prints the info and saves lab09/results/env.json"""
import psutil

from common import env_info, save_json, SEED, WARMUP, REPS, MAX_THREADS, DEFAULT_THREADS

if __name__ == "__main__":
    info = env_info()
    info.update(seed=SEED, warmup=WARMUP, reps=REPS, max_threads=MAX_THREADS, default_threads=DEFAULT_THREADS)
    info["cpu_load_percent_1s"] = psutil.cpu_percent(interval=1)
    info["ram_used_percent"] = psutil.virtual_memory().percent
    for k, v in info.items():
        print(f"{k:22s} {v}")
    problems = []
    if info["plugged_in"] is False:
        problems.append("laptop is on battery: plug in the charger")
    if info["cpu_load_percent_1s"] > 15:
        problems.append(f"CPU already {info['cpu_load_percent_1s']}% busy: close other apps (browser, Teams, OneDrive sync...)")
    print("\nCONDITIONS OK" if not problems else "\nFIX BEFORE MEASURING:\n- " + "\n- ".join(problems))
    save_json(info, "env.json")
