"""E000050 training entry point: label-noise sweep (AdamW).

python -m src.main --stage smoke                  # 200 steps per (task, arm) at noise 0.3
python -m src.main --stage tune  [--task T]       # random search per (task, noise, arm): own draws, mean validation nRMSE over 3 tuning seeds
python -m src.main --stage final [--task T]       # 10 seeds per (task, noise, arm); each seed draws new inputs and new noise
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import FitNet

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
ARMS = list(SPACE["arms"])


def key(task, noise, arm):
    return f"{task}_n{str(noise).replace('.', 'p')}_{arm}"


def sample_trials(task, noise, arm):
    """INDEPENDENT draws: every (task, noise, arm) has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(key(task, noise, arm).encode())])
    names = [k for k in SPACE["space"] if k != "input_noise" or arm == "mlp_aug"]
    u = rng.uniform(size=(SPACE["n_trials"], len(names)))
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(names):
            lo, hi = SPACE["space"][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


def fit_one(arm, cfg, seed, steps, d):
    torch.manual_seed(seed)
    xtr, ytr = d["train"]
    model = FitNet(arm, xtr.shape[1], cfg["head_init_mult"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 1.0 - cfg["one_minus_beta2"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    tau = cfg.get("input_noise", 0.0)
    t0 = time.monotonic()
    for _ in range(steps):
        model.train()
        x = xtr + tau * torch.randn_like(xtr) if tau > 0 else xtr
        loss = F.mse_loss(model(x), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
    torch.cuda.synchronize()
    secs = time.monotonic() - t0
    model.eval()
    with torch.no_grad():
        res = {k: float(F.mse_loss(model(d[k][0]), d[k][1]).sqrt()) for k in ("val", "test")}     # val: against the noisy validation target; test: against the CLEAN target (nRMSE)
    div = not (math.isfinite(res["val"]) and math.isfinite(res["test"]))
    if div:
        res = {"val": 10.0, "test": 10.0}
    return {"val_nrmse": res["val"], "test_nrmse": res["test"], "train_seconds": secs, "diverged": div, "params": sum(p.numel() for p in model.parameters())}


def tune_trial(arm, cfg, d):
    rs = [fit_one(arm, cfg, sd, SPACE["steps"], d) for sd in SPACE["tune_seeds"]]
    return {"val_nrmse": float(np.mean([r["val_nrmse"] for r in rs])), "val_nrmse_by_seed": [r["val_nrmse"] for r in rs],
            "test_nrmse": float(np.mean([r["test_nrmse"] for r in rs])), "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs), "params": rs[0]["params"]}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("test_nrmse", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--task", choices=SPACE["tasks"])
    a = ap.parse_args()
    tasks = [a.task] if a.task else SPACE["tasks"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    for task in tasks:
        for noise in ([0.3] if a.stage == "smoke" else SPACE["noise"]):
            d = data.load(task, DEV, SPACE["tune_data_seed"], noise)
            for arm in ARMS:
                k = key(task, noise, arm)
                if a.stage == "smoke":
                    cfg = {"lr": 3e-3, "weight_decay": 1e-4, "head_init_mult": 1.0, "one_minus_beta2": 0.001, "input_noise": 0.05 if arm == "mlp_aug" else 0.0}
                    print(k, run_logged(f"smoke-{k}", lambda: fit_one(arm, cfg, 0, 200, d)), flush=True)
                elif a.stage == "tune":
                    for i, cfg in enumerate(sample_trials(task, noise, arm)):
                        out = RES / "tune" / f"{k}_trial{i:02d}.json"
                        if out.exists():
                            continue
                        r = run_logged(f"tune-{k}-t{i}", lambda: tune_trial(arm, cfg, d))
                        out.write_text(json.dumps({"task": task, "noise": noise, "arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print("tuned", k, flush=True)
                else:
                    ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{k}_trial*.json"))]
                    best = min(ts, key=lambda t: t["val_nrmse"])
                    cfg = best["cfg"]
                    (ROOT / "configs" / f"best_{k}.yaml").write_text(yaml.safe_dump({"task": task, "noise": noise, "arm": arm, "val_nrmse": best["val_nrmse"],
                        "median_val_nrmse": float(np.median([t["val_nrmse"] for t in ts])), **cfg}), encoding="utf-8")
                    for seed in SPACE["final_seeds"]:
                        out = RES / "final" / f"{k}_seed{seed}.json"
                        if out.exists():
                            continue
                        ds = data.load(task, DEV, SPACE["final_data_seed_base"] + seed, noise)
                        r = run_logged(f"final-{k}-s{seed}", lambda: fit_one(arm, cfg, seed, SPACE["steps"], ds))
                        out.write_text(json.dumps({"task": task, "noise": noise, "arm": arm, "seed": seed, "data_seed": SPACE["final_data_seed_base"] + seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print("final", k, flush=True)


if __name__ == "__main__":
    main()
