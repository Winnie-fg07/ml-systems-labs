"""Part 6: energy and carbon of ONE training run and ONE inference run, estimated with CodeCarbon.
  training run : train BigCNN from scratch for EPOCHS epoch(s) on the 55k Fashion-MNIST training images
  inference run: batch-1 inference over the 10k test images, PASSES times (long enough for CodeCarbon to sample)
COUNTRY = POL (Poland) picks the grid carbon intensity. Takes about 1-2 minutes.
Run:  python lab09/src/energy.py"""
import os
import time

import torch
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from common import RESULTS, SEED, BigCNN, set_seed, load_model, save_json

COUNTRY = "POL"   # Poland (ISO-3), sets the grid carbon intensity
EPOCHS = 1
PASSES = 5


def data():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
    test = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
    train, _ = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SEED))
    return (DataLoader(train, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED)),
            DataLoader(test, batch_size=1))


def tracked(name, fn):
    tr = OfflineEmissionsTracker(project_name=f"lab09_{name}", country_iso_code=COUNTRY, measure_power_secs=1,
                                 output_dir=RESULTS, log_level="error")
    tr.start()
    t0 = time.perf_counter()
    count = fn()
    dur = time.perf_counter() - t0
    kg = tr.stop()
    d = tr.final_emissions_data
    r = dict(run=name, seconds=dur, items=count, energy_kwh=d.energy_consumed, cpu_kwh=d.cpu_energy,
             ram_kwh=d.ram_energy, cpu_power_w=d.cpu_power, ram_power_w=d.ram_power, co2_g=kg * 1000,
             country=d.country_name, cpu_model=d.cpu_model, tracking_mode=getattr(d, "tracking_mode", None))
    r["wh_per_item"] = r["energy_kwh"] * 1000 / count
    r["co2_mg_per_item"] = r["co2_g"] * 1000 / count
    r["grid_g_per_kwh"] = r["co2_g"] / r["energy_kwh"] if r["energy_kwh"] else None
    return r


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    set_seed()
    train_loader, test_loader = data()
    test_images = [x for x, _ in test_loader]   # load the test set into memory first (not tracked)

    def train():
        m = BigCNN()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        n = 0
        for _ in range(EPOCHS):
            m.train()
            for x, y in train_loader:
                opt.zero_grad()
                F.cross_entropy(m(x), y).backward()
                opt.step()
                n += len(y)
        return n

    model = load_model()

    def infer():
        n = 0
        with torch.inference_mode():
            for _ in range(PASSES):
                for x in test_images:
                    model(x)
                    n += 1
        return n

    rows = [tracked("training", train), tracked("inference", infer)]
    save_json(rows, "energy.json")
    for r in rows:
        print(f"\n{r['run']}: {r['items']:,} {'training samples' if r['run'] == 'training' else 'single-image inferences'} "
              f"in {r['seconds']:.1f} s")
        print(f"  energy {r['energy_kwh'] * 1000:.4f} Wh (CPU {r['cpu_kwh'] * 1000:.4f}, RAM {r['ram_kwh'] * 1000:.4f})  "
              f"avg CPU power {r['cpu_power_w']:.1f} W")
        print(f"  CO2eq {r['co2_g']:.4f} g  ({r['country']}, {r['grid_g_per_kwh'] or 0:.0f} g/kWh)")
        print(f"  per item: {r['wh_per_item'] * 1000:.5f} mWh, {r['co2_mg_per_item']:.5f} mg CO2eq")
        print(f"  CodeCarbon CPU model: {r['cpu_model']}  tracking: {r['tracking_mode']}")
    tr, inf = rows
    print(f"\none training sample costs {tr['wh_per_item'] / inf['wh_per_item']:.1f}x the energy of one inference")
    print(f"inferences needed to equal this training run: {tr['energy_kwh'] / inf['wh_per_item'] * 1000:,.0f}")
    print("saved lab09/results/energy.json (+ emissions.csv from CodeCarbon)")
