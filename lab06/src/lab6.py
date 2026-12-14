import os, sys, time, copy, random, argparse, statistics, contextlib
from pathlib import Path
import numpy as np
import psutil
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, RandomSampler, random_split, Subset
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(LAB, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
DATA = os.path.abspath(os.path.join(LAB, "..", "data"))

WORKERS = [0, 1, 2, 4, 8]
BATCHES = [32, 64, 128, 256, 512]
TRACK = True


def rpath(name):
    return os.path.join(RESULTS, name)


# ---------------------------------------------------------------- helpers
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


def make_cfg(base, **kw):
    c = copy.deepcopy(base)
    for k, v in kw.items():
        sec, key = k.split("__")
        c[sec][key] = v
    return c


def build_model(name):
    sys.path.insert(0, os.path.join(LAB, "..", "lab03", "src"))
    from lab3 import MLP, CNN, PatchAttention
    return {"MLP": MLP, "CNN": CNN, "Attention": PatchAttention}[name]()


def build_opt(cfg, model):
    t = cfg["train"]
    if t["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"])
    return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"])


def build_sched(cfg, opt):
    t = cfg["train"]
    s = t["scheduler"]
    if s == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    if s == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=1)
    return None


_SETS = {}


def get_sets(quick):
    if quick in _SETS:
        return _SETS[quick]
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(root=DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root=DATA, train=False, download=True, transform=tf)
    tr, va = random_split(full, [55000, 5000],
                          generator=torch.Generator().manual_seed(42))
    if quick:
        tr = Subset(tr, range(10000))
    _SETS[quick] = (tr, va, test)
    return _SETS[quick]


def evaluate(model, loader):
    model.eval()
    c = n = 0
    with torch.no_grad():
        for x, y in loader:
            c += (model(x).argmax(1) == y).sum().item()
            n += len(y)
    return c / n


# ---------------------------------------------------------------- MLflow
def ml_start(name, cfg):
    if not TRACK:
        return contextlib.nullcontext()
    import mlflow
    mlflow.set_tracking_uri(Path(RESULTS, "mlruns").as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    run = mlflow.start_run(run_name=name)
    mlflow.log_params(flat(cfg))
    return run


def ml_log(metrics, step=None):
    if TRACK:
        import mlflow
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


def ml_art(path):
    if TRACK and os.path.exists(path):
        import mlflow
        mlflow.log_artifact(path)


# ---------------------------------------------------------------- training
def train_run(cfg, name, stop_after=None, resume=False):
    set_seed(cfg["seed"])
    os.makedirs(CKPT, exist_ok=True)
    d, t = cfg["data"], cfg["train"]
    tr, va, te = get_sets(d["quick"])
    g = torch.Generator()
    nw = d["num_workers"]
    loader = DataLoader(tr, batch_size=d["batch_size"],
                        sampler=RandomSampler(tr, generator=g),
                        num_workers=nw, persistent_workers=nw > 0)
    val_loader = DataLoader(va, batch_size=512)
    test_loader = DataLoader(te, batch_size=512)
    model = build_model(cfg["model"])
    opt = build_opt(cfg, model)
    sched = build_sched(cfg, opt)
    loss_fn = nn.CrossEntropyLoss()
    accum = t["accum_steps"]
    history, start = [], 0
    ckpt_path = os.path.join(CKPT, name + ".pt")

    if resume:
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck["sched"] is not None:
            sched.load_state_dict(ck["sched"])
        history, start = ck["history"], ck["epoch"]
        torch.set_rng_state(ck["rng"])
        print(f"[{name}] resumed from the checkpoint saved after epoch {start}")

    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = base
    new_rows = []
    with ml_start(name + ("_resumed" if resume else ""), cfg):
        for epoch in range(start, t["epochs"]):
            g.manual_seed(cfg["seed"] + epoch)   # same shuffle for the same epoch
            model.train()
            tot, n = 0.0, 0
            t0 = time.perf_counter()
            opt.zero_grad()
            for i, (x, y) in enumerate(loader):
                loss = loss_fn(model(x), y)
                (loss / accum).backward()
                if (i + 1) % accum == 0 or (i + 1) == len(loader):
                    opt.step()
                    opt.zero_grad()
                tot += loss.item() * len(y)
                n += len(y)
                if i % 20 == 0:
                    peak = max(peak, proc.memory_info().rss)
            tt = time.perf_counter() - t0
            val_acc = evaluate(model, val_loader)
            peak = max(peak, proc.memory_info().rss)
            lr_now = opt.param_groups[0]["lr"]
            if sched is not None:
                if t["scheduler"] == "plateau":
                    sched.step(val_acc)
                else:
                    sched.step()
            rec = {"run": name, "epoch": epoch + 1, "lr": lr_now,
                   "train_loss": tot / n, "val_acc": val_acc,
                   "train_time_s": tt, "samples_per_s": n / tt}
            history.append(rec)
            new_rows.append(rec)
            ml_log({"train_loss": rec["train_loss"], "val_acc": val_acc,
                    "lr": lr_now, "samples_per_s": rec["samples_per_s"]}, step=epoch + 1)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched is not None else None,
                        "epoch": epoch + 1, "history": history,
                        "rng": torch.get_rng_state()}, ckpt_path)
            print(f"[{name}] epoch {epoch + 1}/{t['epochs']} lr={lr_now:.5f} "
                  f"train_loss={rec['train_loss']:.4f} val_acc={val_acc:.4f} "
                  f"{rec['samples_per_s']:.0f} samples/s")
            if stop_after and epoch + 1 == stop_after:
                print(f"[{name}] simulated interruption after epoch {stop_after}")
                return history, None, {}

        test_acc = evaluate(model, test_loader)
        mib = 1024 * 1024
        info = {"test_acc": test_acc, "val_acc": history[-1]["val_acc"],
                "samples_per_s": statistics.mean(r["samples_per_s"] for r in new_rows),
                "peak_rss_mib": peak / mib, "rss_delta_mib": (peak - base) / mib}
        ml_log({"test_acc": test_acc, "throughput_samples_per_s": info["samples_per_s"],
                "peak_rss_mib": info["peak_rss_mib"]})
        ml_art(ckpt_path)
    return history, test_acc, info


def cmd_train(cfg):
    import pandas as pd
    hist, test_acc, info = train_run(cfg, "main")
    pd.DataFrame(hist).to_csv(rpath("main_training_log.csv"), index=False)
    print(f"Final test accuracy: {test_acc:.4f}")


# ---------------------------------------------------------------- task 2: profiler
def cmd_profile(cfg):
    import pandas as pd
    from torch.profiler import profile, record_function, ProfilerActivity
    set_seed(cfg["seed"])
    tr, _, _ = get_sets(cfg["data"]["quick"])
    loader = DataLoader(tr, batch_size=cfg["data"]["batch_size"], shuffle=True,
                        num_workers=cfg["data"]["num_workers"])
    model = build_model(cfg["model"])
    opt = build_opt(cfg, model)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for k, (x, y) in enumerate(loader):          # warm-up, not profiled
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        if k == 4:
            break
    wall = {"data_loading": 0.0, "forward": 0.0, "backward": 0.0, "optimizer_step": 0.0}
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        it = iter(loader)
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                try:
                    x, y = next(it)
                except StopIteration:
                    break
            t1 = time.perf_counter()
            with record_function("forward"):
                loss = loss_fn(model(x), y)
            t2 = time.perf_counter()
            with record_function("backward"):
                loss.backward()
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad()
            t4 = time.perf_counter()
            wall["data_loading"] += t1 - t0
            wall["forward"] += t2 - t1
            wall["backward"] += t3 - t2
            wall["optimizer_step"] += t4 - t3
    ev = {e.key: e for e in prof.key_averages()}
    prof_us = {k: (ev[k].cpu_time_total if k in ev else 0.0) for k in wall}
    tp, tw = sum(prof_us.values()), sum(wall.values())
    rows = [{"phase": k,
             "profiler_ms": round(prof_us[k] / 1000, 1),
             "profiler_share_pct": round(100 * prof_us[k] / tp, 1) if tp else None,
             "wallclock_ms": round(wall[k] * 1000, 1),
             "wallclock_share_pct": round(100 * wall[k] / tw, 1)} for k in wall]
    df = pd.DataFrame(rows)
    df.to_csv(rpath("profile_breakdown.csv"), index=False)
    with open(rpath("profile_top_ops.txt"), "w", encoding="utf-8") as f:
        f.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
    print(df.to_string(index=False))
    with ml_start("profile_one_epoch", cfg):
        for r in rows:
            ml_log({f"{r['phase']}_share_pct": r["wallclock_share_pct"]})
        ml_art(rpath("profile_breakdown.csv"))
        ml_art(rpath("profile_top_ops.txt"))


# ---------------------------------------------------------------- task 3: workers
def cmd_workers(cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_seed(cfg["seed"])
    tr, _, _ = get_sets(cfg["data"]["quick"])
    bs = cfg["data"]["batch_size"]
    n = len(tr)
    print("CPU cores:", os.cpu_count(), "| torch threads:", torch.get_num_threads())
    loss_fn = nn.CrossEntropyLoss()
    rows = []
    with ml_start("workers_study", cfg):
        for w in WORKERS:
            loader = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=w,
                                persistent_workers=w > 0)
            for _ in zip(range(20), loader):     # warm-up: starts the workers
                pass
            t0 = time.perf_counter()
            for _ in loader:
                pass
            data_s = time.perf_counter() - t0
            model = build_model(cfg["model"])
            opt = build_opt(cfg, model)
            model.train()
            t0 = time.perf_counter()
            for x, y in loader:
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
            train_s = time.perf_counter() - t0
            rows.append({"num_workers": w, "data_only_s": round(data_s, 2),
                         "data_only_samples_per_s": round(n / data_s),
                         "train_epoch_s": round(train_s, 2),
                         "train_samples_per_s": round(n / train_s)})
            print(rows[-1])
            ml_log({"data_only_samples_per_s": n / data_s,
                    "train_samples_per_s": n / train_s}, step=w)
            del loader
        df = pd.DataFrame(rows)
        df.to_csv(rpath("workers.csv"), index=False)
        print(df.to_string(index=False))
        plt.figure(figsize=(6, 4))
        plt.plot(df["num_workers"], df["data_only_samples_per_s"], "o-", label="data loading only")
        plt.plot(df["num_workers"], df["train_samples_per_s"], "s-", label="full training epoch")
        plt.xlabel("num_workers")
        plt.ylabel("Throughput (samples/s)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(rpath("workers.png"), dpi=150)
        ml_art(rpath("workers.csv"))
        ml_art(rpath("workers.png"))


# ---------------------------------------------------------------- task 4: batch size
def cmd_batch(cfg):
    import pandas as pd
    rows = []
    for bs in BATCHES:
        c = make_cfg(cfg, data__batch_size=bs, train__epochs=5)
        _, test_acc, info = train_run(c, f"batch_{bs}")
        rows.append({"batch_size": bs, "samples_per_s": round(info["samples_per_s"]),
                     "peak_rss_mib": round(info["peak_rss_mib"], 1),
                     "rss_increase_mib": round(info["rss_delta_mib"], 1),
                     "val_acc": round(info["val_acc"], 4), "test_acc": round(test_acc, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(rpath("batch_study.csv"), index=False)
    print(df.to_string(index=False))


# ---------------------------------------------------------------- task 5: schedules and optimizers
def cmd_sched(cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    variants = [
        ("adam_constant", dict(train__optimizer="adam", train__lr=0.001, train__scheduler="none")),
        ("adam_StepLR", dict(train__optimizer="adam", train__lr=0.001, train__scheduler="step")),
        ("adam_Cosine", dict(train__optimizer="adam", train__lr=0.001, train__scheduler="cosine")),
        ("adam_ReduceLROnPlateau", dict(train__optimizer="adam", train__lr=0.001, train__scheduler="plateau")),
        ("sgd_momentum_constant", dict(train__optimizer="sgd", train__lr=0.01, train__scheduler="none")),
    ]
    rows, curves = [], {}
    for name, kw in variants:
        c = make_cfg(cfg, train__epochs=10, **kw)
        hist, test_acc, info = train_run(c, name)
        curves[name] = [r["val_acc"] for r in hist]
        rows.append({"run": name, "best_val_acc": round(max(curves[name]), 4),
                     "final_val_acc": round(hist[-1]["val_acc"], 4),
                     "final_train_loss": round(hist[-1]["train_loss"], 4),
                     "test_acc": round(test_acc, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(rpath("scheduler_optimizer_study.csv"), index=False)
    print(df.to_string(index=False))
    plt.figure(figsize=(7, 4.5))
    for k, v in curves.items():
        plt.plot(range(1, len(v) + 1), v, label=k)
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(rpath("scheduler_curves.png"), dpi=150)


# ---------------------------------------------------------------- task 6: gradient accumulation
def cmd_accum(cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = make_cfg(cfg, data__batch_size=256, train__accum_steps=1, train__epochs=5)
    b = make_cfg(cfg, data__batch_size=64, train__accum_steps=4, train__epochs=5)
    ha, ta, ia = train_run(a, "accum_batch256")
    hb, tb, ib = train_run(b, "accum_batch64_x4")
    df = pd.DataFrame({
        "epoch": [r["epoch"] for r in ha],
        "loss_batch256": [round(r["train_loss"], 4) for r in ha],
        "loss_64x4": [round(r["train_loss"], 4) for r in hb],
        "val_acc_batch256": [round(r["val_acc"], 4) for r in ha],
        "val_acc_64x4": [round(r["val_acc"], 4) for r in hb]})
    df.to_csv(rpath("accumulation.csv"), index=False)
    print(df.to_string(index=False))
    print(f"Test accuracy: batch 256 = {ta:.4f}, batch 64 x 4 = {tb:.4f}")
    print(f"Throughput: batch 256 = {ia['samples_per_s']:.0f}, 64 x 4 = {ib['samples_per_s']:.0f} samples/s")
    plt.figure(figsize=(6, 4))
    plt.plot(df["epoch"], df["loss_batch256"], "o-", label="batch 256")
    plt.plot(df["epoch"], df["loss_64x4"], "s--", label="batch 64, accumulation 4")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rpath("accumulation.png"), dpi=150)


# ---------------------------------------------------------------- task 7: interrupt and resume
def cmd_resume(cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = make_cfg(cfg, train__epochs=6)
    ref, _, _ = train_run(c, "resume_ref")                      # uninterrupted
    train_run(c, "resume_run", stop_after=3)                    # stops after epoch 3
    res, test_acc, _ = train_run(c, "resume_run", resume=True)  # continues to epoch 6
    df = pd.DataFrame({
        "epoch": [r["epoch"] for r in ref],
        "train_loss_uninterrupted": [r["train_loss"] for r in ref],
        "train_loss_resumed": [r["train_loss"] for r in res],
        "val_acc_uninterrupted": [r["val_acc"] for r in ref],
        "val_acc_resumed": [r["val_acc"] for r in res]})
    df["abs_loss_diff"] = (df["train_loss_uninterrupted"] - df["train_loss_resumed"]).abs()
    df.to_csv(rpath("resume.csv"), index=False)
    print(df.round(6).to_string(index=False))
    print(f"Max loss difference between the two curves: {df['abs_loss_diff'].max():.2e}")
    plt.figure(figsize=(6, 4))
    plt.plot(df["epoch"], df["train_loss_uninterrupted"], "o-", label="uninterrupted")
    plt.plot(df["epoch"], df["train_loss_resumed"], "s--", label="interrupted at 3, resumed")
    plt.axvline(3, color="gray", linestyle=":")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rpath("resume.png"), dpi=150)


COMMANDS = {"train": cmd_train, "profile": cmd_profile, "workers": cmd_workers,
            "batch": cmd_batch, "sched": cmd_sched, "accum": cmd_accum,
            "resume": cmd_resume}


def main():
    global TRACK
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    ap.add_argument("--config", default=os.path.join(LAB, "config.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    TRACK = not a.no_mlflow
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if a.quick:
        cfg["data"]["quick"] = True
    os.makedirs(RESULTS, exist_ok=True)
    for cmd in (list(COMMANDS) if a.command == "all" else [a.command]):
        print(f"\n=================== {cmd} ===================")
        COMMANDS[cmd](cfg)


if __name__ == "__main__":
    main()