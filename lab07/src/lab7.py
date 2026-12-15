import os, io, time, copy, random, argparse, statistics
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets
from thop import profile as thop_profile

SEED = 42
BATCH = 128
LR = 1e-3
BASE_EPOCHS = 6
FT_EPOCHS = 3
STUDENT_EPOCHS = 10
SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACS = [0.10, 0.25, 0.50]
T_TEMP = 4.0
ALPHA = 0.5
DISTILL_SEEDS = [42, 43, 44]
ENERGY_SECONDS = 8
USE_ENERGY = True
QUICK = False

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(LAB, "results")
DATA = os.path.abspath(os.path.join(LAB, "..", "data"))


def rpath(name):
    return os.path.join(RESULTS, name)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ model
class CNN(nn.Module):
    def __init__(self, c1=32, c2=64, hidden=320):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def layers(model):
    return [("conv1", model.conv1), ("conv2", model.conv2),
            ("fc1", model.fc1), ("fc2", model.fc2)]


# ------------------------------------------------------------------ data
_DATA = {}


def get_data():
    if _DATA:
        return _DATA
    tr = datasets.FashionMNIST(root=DATA, train=True, download=True)
    te = datasets.FashionMNIST(root=DATA, train=False, download=True)

    def prep(ds):
        x = ds.data.float().div(255).sub(0.2860).div(0.3530).unsqueeze(1)
        return x, ds.targets.clone()

    X, y = prep(tr)
    Xte, yte = prep(te)
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    tri, vai = perm[:55000], perm[55000:]
    Xtr, ytr = X[tri], y[tri]
    if QUICK:
        Xtr, ytr = Xtr[:10000], ytr[:10000]
    _DATA.update(Xtr=Xtr, ytr=ytr, Xva=X[vai], yva=y[vai], Xte=Xte, yte=yte)
    return _DATA


def evaluate(model, X, y):
    model.eval()
    c = 0
    with torch.no_grad():
        for i in range(0, len(X), 1000):
            c += (model(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
    return c / len(X)


# ------------------------------------------------------------------ training
def distill_loss(s_logits, t_logits, y):
    ce = F.cross_entropy(s_logits, y)
    kl = F.kl_div(F.log_softmax(s_logits / T_TEMP, dim=1),
                  F.softmax(t_logits / T_TEMP, dim=1), reduction="batchmean")
    return ALPHA * ce + (1 - ALPHA) * T_TEMP ** 2 * kl


def apply_masks(model, masks):
    with torch.no_grad():
        for n, m in layers(model):
            m.weight.mul_(masks[n])


def train(model, d, epochs, masks=None, teacher_logits=None, seed=SEED, tag=""):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    X, y = d["Xtr"], d["ytr"]
    n = len(X)
    for ep in range(1, epochs + 1):
        model.train()
        tot, t0 = 0.0, time.perf_counter()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            out = model(X[idx])
            if teacher_logits is None:
                loss = F.cross_entropy(out, y[idx])
            else:
                loss = distill_loss(out, teacher_logits[idx], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if masks is not None:
                apply_masks(model, masks)      # mask stays fixed
            tot += loss.item() * len(idx)
        print(f"[{tag}] epoch {ep}/{epochs} loss={tot / n:.4f} "
              f"({time.perf_counter() - t0:.0f} s)")


# ------------------------------------------------------------------ measurements
def latency_ms(model, batch, runs, warmup=5):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    ts = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def median_us(fn, runs=200, warmup=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e6)
    return statistics.median(ts)


def dense_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def container_sizes(model):
    """Same container (npz) for dense, CSR and zip-compressed dense, so sizes are comparable."""
    dense, csr = {}, {}
    for n, m in layers(model):
        W = m.weight.detach().numpy()
        b = m.bias.detach().numpy()
        dense[n + "_w"], dense[n + "_b"] = W, b
        c = sp.csr_matrix(W.reshape(W.shape[0], -1))
        csr[n + "_data"], csr[n + "_idx"], csr[n + "_ptr"], csr[n + "_b"] = (
            c.data, c.indices, c.indptr, b)
    out = []
    for fn, arrs in ((np.savez, dense), (np.savez, csr), (np.savez_compressed, dense)):
        buf = io.BytesIO()
        fn(buf, **arrs)
        out.append(buf.getbuffer().nbytes / 1024)
    return out   # dense_kb, csr_kb, dense_zip_kb


def fc1_bench(model):
    W = model.fc1.weight.detach()
    x = torch.randn(W.shape[1], 1)
    with torch.no_grad():
        dense = median_us(lambda: W @ x)
        try:
            Wc = W.to_sparse_csr()
            sparse = median_us(lambda: Wc @ x)
        except Exception as e:
            print("CSR matmul not available:", type(e).__name__)
            sparse = float("nan")
    return dense, sparse


def energy_j_per_1k(model):
    """Estimated by codecarbon (on most Windows PCs a CPU power model, not a meter)."""
    try:
        from codecarbon import EmissionsTracker
        model.eval()
        x = torch.randn(128, 1, 28, 28)
        tr = EmissionsTracker(measure_power_secs=1, save_to_file=False, log_level="error")
        tr.start()
        t0, n = time.perf_counter(), 0
        with torch.no_grad():
            while time.perf_counter() - t0 < ENERGY_SECONDS:
                model(x)
                n += 128
        tr.stop()
        data = getattr(tr, "final_emissions_data", None)
        kwh = data.energy_consumed if data is not None else tr._total_energy.kWh
        return float(kwh * 3.6e6 / (n / 1000))
    except Exception as e:
        print("energy measurement failed:", type(e).__name__, str(e)[:100])
        return float("nan")


def profile_model(model, name, d, energy=False):
    model.eval()
    m2 = copy.deepcopy(model)
    macs, _ = thop_profile(m2, inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
    return {
        "model": name,
        "params": sum(p.numel() for p in model.parameters()),
        "dense_size_kb": round(dense_bytes(model) / 1024, 1),
        "macs_m": round(macs / 1e6, 3),
        "test_acc": round(evaluate(model, d["Xte"], d["yte"]), 4),
        "latency_b1_ms": round(latency_ms(model, 1, 100), 4),
        "latency_b128_ms": round(latency_ms(model, 128, 20), 4),
        "energy_j_per_1k": round(energy_j_per_1k(model), 4) if (energy and USE_ENERGY) else None,
    }


# ------------------------------------------------------------------ pruning helpers
def make_masks(model, s, mode):
    ls = layers(model)
    if s == 0:
        return {n: torch.ones_like(m.weight) for n, m in ls}
    if mode == "global":
        allw = torch.cat([m.weight.detach().abs().flatten() for _, m in ls])
        thr = torch.kthvalue(allw, int(s * allw.numel())).values
        return {n: (m.weight.detach().abs() > thr).float() for n, m in ls}
    masks = {}
    for n, m in ls:
        w = m.weight.detach().abs()
        thr = torch.kthvalue(w.flatten(), int(s * w.numel())).values
        masks[n] = (w > thr).float()
    return masks


def sparsity_report(model):
    zeros, total, parts = 0, 0, []
    for n, m in layers(model):
        z = int((m.weight == 0).sum())
        t = m.weight.numel()
        zeros += z
        total += t
        parts.append(f"{n}:{z / t:.2f}")
    nz_params = (total - zeros) + sum(m.bias.numel() for _, m in layers(model))
    return zeros / total, " ".join(parts), nz_params


def structured_prune(base, frac):
    k1 = max(1, round(base.conv1.out_channels * (1 - frac)))
    k2 = max(1, round(base.conv2.out_channels * (1 - frac)))
    n1 = base.conv1.weight.detach().flatten(1).norm(dim=1)   # L2 norm per filter
    n2 = base.conv2.weight.detach().flatten(1).norm(dim=1)
    keep1 = n1.topk(k1).indices.sort().values
    keep2 = n2.topk(k2).indices.sort().values
    new = CNN(k1, k2, base.fc1.out_features)
    with torch.no_grad():
        new.conv1.weight.copy_(base.conv1.weight[keep1])
        new.conv1.bias.copy_(base.conv1.bias[keep1])
        new.conv2.weight.copy_(base.conv2.weight[keep2][:, keep1])
        new.conv2.bias.copy_(base.conv2.bias[keep2])
        cols = (keep2.unsqueeze(1) * 49 + torch.arange(49)).flatten()
        new.fc1.weight.copy_(base.fc1.weight[:, cols])
        new.fc1.bias.copy_(base.fc1.bias)
        new.fc2.weight.copy_(base.fc2.weight)
        new.fc2.bias.copy_(base.fc2.bias)
    return new


def load_baseline():
    path = rpath("baseline.pt")
    if not os.path.exists(path):
        raise SystemExit("baseline.pt not found. Run the baseline command first.")
    m = CNN(32, 64, 320)
    m.load_state_dict(torch.load(path))
    return m.eval()


# ------------------------------------------------------------------ commands
def cmd_baseline():
    d = get_data()
    set_seed(SEED)
    m = CNN(32, 64, 320)
    print("Baseline parameters:", sum(p.numel() for p in m.parameters()))
    train(m, d, BASE_EPOCHS, tag="baseline")
    torch.save(m.state_dict(), rpath("baseline.pt"))
    row = profile_model(m, "baseline", d, energy=True)
    pd.DataFrame([row]).to_csv(rpath("baseline.csv"), index=False)
    print(pd.DataFrame([row]).T.to_string(header=False))


def cmd_prune():
    d = get_data()
    rows = []
    for mode in ("global", "layerwise"):
        for s in SPARSITIES:
            set_seed(SEED)
            m = load_baseline()
            masks = make_masks(m, s, mode)
            apply_masks(m, masks)
            acc_before = evaluate(m, d["Xte"], d["yte"])
            train(m, d, FT_EPOCHS, masks=masks, tag=f"{mode} sparsity {s}")
            apply_masks(m, masks)
            acc_after = evaluate(m, d["Xte"], d["yte"])
            ws, per_layer, nz = sparsity_report(m)
            dkb, ckb, zkb = container_sizes(m)
            f_dense, f_csr = fc1_bench(m)
            row = {"mode": mode, "sparsity": s, "weight_sparsity": round(ws, 4),
                   "layer_sparsity": per_layer, "nonzero_params": nz,
                   "acc_before_ft": round(acc_before, 4), "acc_after_ft": round(acc_after, 4),
                   "dense_kb": round(dkb, 1), "csr_kb": round(ckb, 1),
                   "dense_zip_kb": round(zkb, 1),
                   "latency_b1_ms": round(latency_ms(m, 1, 100), 4),
                   "latency_b128_ms": round(latency_ms(m, 128, 20), 4),
                   "fc1_dense_us": round(f_dense, 1), "fc1_csr_us": round(f_csr, 1),
                   "energy_j_per_1k": None}
            if mode == "global" and s == 0.9 and USE_ENERGY:
                row["energy_j_per_1k"] = round(energy_j_per_1k(m), 4)
            rows.append(row)
            print(row)
            pd.DataFrame(rows).to_csv(rpath("unstructured.csv"), index=False)
    print(pd.DataFrame(rows).drop(columns="layer_sparsity").to_string(index=False))


def cmd_structured():
    d = get_data()
    rows = []
    for frac in FILTER_FRACS:
        set_seed(SEED)
        base = load_baseline()
        m = structured_prune(base, frac)
        acc_before = evaluate(m, d["Xte"], d["yte"])
        train(m, d, FT_EPOCHS, tag=f"structured {int(frac * 100)}%")
        row = profile_model(m, f"structured_{int(frac * 100)}pct", d, energy=True)
        row.update(filters_removed=frac, c1=m.conv1.out_channels, c2=m.conv2.out_channels,
                   acc_before_ft=round(acc_before, 4), acc_after_ft=row["test_acc"])
        rows.append(row)
        print(row)
        pd.DataFrame(rows).to_csv(rpath("structured.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_distill():
    d = get_data()
    teacher = load_baseline()
    with torch.no_grad():
        tl = torch.cat([teacher(d["Xtr"][i:i + 1000]) for i in range(0, len(d["Xtr"]), 1000)])
    print(f"Teacher test accuracy: {evaluate(teacher, d['Xte'], d['yte']):.4f}")
    runs, prof = [], {}
    for seed in DISTILL_SEEDS:
        for kind in ("plain", "distilled"):
            set_seed(seed)                       # same initial weights for both kinds
            s = CNN(16, 32, 64)
            if seed == DISTILL_SEEDS[0] and kind == "plain":
                print("Student parameters:", sum(p.numel() for p in s.parameters()))
            train(s, d, STUDENT_EPOCHS, seed=seed,
                  teacher_logits=tl if kind == "distilled" else None,
                  tag=f"student {kind} seed {seed}")
            acc = evaluate(s, d["Xte"], d["yte"])
            runs.append({"kind": kind, "seed": seed, "test_acc": round(acc, 4)})
            print(runs[-1])
            if seed == DISTILL_SEEDS[0]:
                prof[kind] = profile_model(s, f"student_{kind}", d, energy=True)
    r = pd.DataFrame(runs)
    r.to_csv(rpath("distill_runs.csv"), index=False)
    out = []
    for kind in ("plain", "distilled"):
        a = r[r["kind"] == kind]["test_acc"]
        row = dict(prof[kind])
        row["acc_mean"] = round(a.mean(), 4)
        row["acc_std"] = round(a.std(ddof=1), 4) if len(a) > 1 else None
        out.append(row)
    pd.DataFrame(out).to_csv(rpath("distill_summary.csv"), index=False)
    piv = r.pivot(index="seed", columns="kind", values="test_acc")
    piv["gain_from_teacher"] = (piv["distilled"] - piv["plain"]).round(4)
    print(piv.to_string())
    print(pd.DataFrame(out).to_string(index=False))


def cmd_plot():
    un = pd.read_csv(rpath("unstructured.csv"))
    st = pd.read_csv(rpath("structured.csv"))
    base = pd.read_csv(rpath("baseline.csv")).iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for mode, mk in (("global", "o"), ("layerwise", "s")):
        u = un[un["mode"] == mode]
        ax[0].plot(u["sparsity"], u["acc_after_ft"], marker=mk, label=f"{mode}, after fine-tune")
        ax[0].plot(u["sparsity"], u["acc_before_ft"], marker=mk, linestyle="--",
                   alpha=0.5, label=f"{mode}, before fine-tune")
    ax[0].set_xlabel("Weight sparsity")
    ax[0].set_ylabel("Test accuracy")
    ax[0].set_title("Unstructured (magnitude) pruning")
    ax[0].legend(fontsize=7)
    xs = [0] + list(st["filters_removed"])
    ax[1].plot(xs, [base["test_acc"]] + list(st["acc_after_ft"]), "o-", label="after fine-tune")
    ax[1].plot(list(st["filters_removed"]), st["acc_before_ft"], "o--", alpha=0.5,
               label="before fine-tune")
    ax[1].set_xlabel("Fraction of filters removed (both conv layers)")
    ax[1].set_ylabel("Test accuracy")
    ax[1].set_title("Structured (L2 filter) pruning")
    ax[1].legend(fontsize=8)
    g = un[un["mode"] == "global"]
    ax[2].plot(g["sparsity"], g["latency_b1_ms"], "o-", label="unstructured (dense kernels)")
    ax[2].set_xlabel("Weight sparsity (unstructured)")
    ax[2].set_ylabel("Batch-1 latency (ms)")
    ax2 = ax[2].twiny()
    ax2.plot([0] + list(st["filters_removed"]), [base["latency_b1_ms"]] + list(st["latency_b1_ms"]),
             "s-", color="tab:red", label="structured")
    ax2.set_xlabel("Fraction of filters removed (structured, red)")
    ax[2].set_title("Latency")
    ax[2].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(rpath("sparsity_curves.png"), dpi=150)
    print("Saved sparsity_curves.png")


def cmd_summary():
    base = pd.read_csv(rpath("baseline.csv")).iloc[0]
    un = pd.read_csv(rpath("unstructured.csv"))
    st = pd.read_csv(rpath("structured.csv"))
    ds = pd.read_csv(rpath("distill_summary.csv"))
    g = un[(un["mode"] == "global") & np.isclose(un["sparsity"], 0.9)].iloc[0]
    s50 = st[np.isclose(st["filters_removed"], 0.5)].iloc[0]
    plain = ds[ds["model"] == "student_plain"].iloc[0]
    dist = ds[ds["model"] == "student_distilled"].iloc[0]
    rows = [
        {"model": "Baseline CNN", "data": "55k labelled images",
         "params": int(base["params"]), "size_kb": base["dense_size_kb"],
         "macs_m": base["macs_m"], "latency_b1_ms": base["latency_b1_ms"],
         "energy_j_per_1k": base["energy_j_per_1k"], "test_acc": base["test_acc"]},
        {"model": "Global pruning 90% (dense kernels, size in CSR)",
         "data": "same + 3 fine-tune epochs", "params": int(g["nonzero_params"]),
         "size_kb": g["csr_kb"], "macs_m": base["macs_m"],
         "latency_b1_ms": g["latency_b1_ms"], "energy_j_per_1k": g["energy_j_per_1k"],
         "test_acc": g["acc_after_ft"]},
        {"model": "Structured pruning 50% filters", "data": "same + 3 fine-tune epochs",
         "params": int(s50["params"]), "size_kb": s50["dense_size_kb"],
         "macs_m": s50["macs_m"], "latency_b1_ms": s50["latency_b1_ms"],
         "energy_j_per_1k": s50["energy_j_per_1k"], "test_acc": s50["acc_after_ft"]},
        {"model": "Student, plain", "data": "55k labelled images",
         "params": int(plain["params"]), "size_kb": plain["dense_size_kb"],
         "macs_m": plain["macs_m"], "latency_b1_ms": plain["latency_b1_ms"],
         "energy_j_per_1k": plain["energy_j_per_1k"], "test_acc": plain["acc_mean"]},
        {"model": "Student, distilled", "data": "55k labels + teacher soft labels (T=4)",
         "params": int(dist["params"]), "size_kb": dist["dense_size_kb"],
         "macs_m": dist["macs_m"], "latency_b1_ms": dist["latency_b1_ms"],
         "energy_j_per_1k": dist["energy_j_per_1k"], "test_acc": dist["acc_mean"]},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(rpath("summary_table.csv"), index=False)
    print(df.to_string(index=False))


COMMANDS = {"baseline": cmd_baseline, "prune": cmd_prune, "structured": cmd_structured,
            "distill": cmd_distill, "plot": cmd_plot, "summary": cmd_summary}


def main():
    global RESULTS, QUICK, USE_ENERGY, BASE_EPOCHS, FT_EPOCHS, STUDENT_EPOCHS, DISTILL_SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-energy", action="store_true")
    a = ap.parse_args()
    USE_ENERGY = not a.no_energy
    if a.quick:
        QUICK = True
        RESULTS = os.path.join(RESULTS, "quick")
        BASE_EPOCHS, FT_EPOCHS, STUDENT_EPOCHS, DISTILL_SEEDS = 2, 1, 2, [42]
    os.makedirs(RESULTS, exist_ok=True)
    print("torch threads:", torch.get_num_threads())
    for c in (list(COMMANDS) if a.command == "all" else [a.command]):
        print(f"\n=================== {c} ===================")
        COMMANDS[c]()


if __name__ == "__main__":
    main()