"""Run isolated trials sequentially and resume completed or interrupted workers."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from palmgrade.optimisation_v2 import RESULTS, configs, read_json, sha256, write_json


def run(name, workdir, config=None):
    workdir.mkdir(parents=True, exist_ok=True)
    result_dir = RESULTS/"trials"/name
    if (result_dir/"complete.json").exists():
        expected = read_json(config) if config else configs()[name]
        manifest = read_json(result_dir/"config.json")
        completed = read_json(result_dir/"complete.json")
        if (manifest["config"] != expected or
            manifest["initial_sha256"] != sha256(ROOT/"runs"/expected["model"]/"best.h5") or
            completed["weights_sha256"] != sha256(workdir/name/completed["weights_file"])):
            raise ValueError("Completed trial does not match its recorded inputs: " + name)
        print("Verified completed", name, flush=True)
        return
    log = workdir / (name + ".log")
    cmd = [sys.executable, str(ROOT/"scripts"/"opt_v2_train.py"), name, "--workdir", str(workdir)]
    if config:
        cmd += ["--config", str(config)]
    print("Running", name, "log", log, flush=True)
    with log.open("a", encoding="utf-8") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
        raise RuntimeError(f"{name} failed with code {result.returncode}; resume by rerunning")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, default=ROOT/"runs"/"optimisation_v2")
    p.add_argument("--stage", choices=["individual", "combine", "all"], default="all")
    a = p.parse_args()
    if a.stage in ("individual", "all"):
        for name in configs():
            run(name, a.workdir)
    if a.stage in ("combine", "all"):
        base = configs()["control"]
        completed = {n: read_json(RESULTS/"trials"/n/"complete.json") for n in configs()}
        control = completed["control"]["selection"]["macro_f1"]
        ranked = sorted((n for n in configs() if n != "control"),
                        key=lambda n: (-completed[n]["selection"]["macro_f1"], completed[n]["selection"]["nll"]))
        families = {"dropout_01":"dropout", "dropout_05":"dropout",
                    "depth_01":"depth", "depth_05":"depth",
                    "lr_low":"lr", "lr_high":"lr"}
        used, chosen, combined = set(), [], dict(base)
        for n in ranked:
            family = families.get(n, n)
            if family in used or completed[n]["selection"]["macro_f1"] <= control + .001:
                continue
            used.add(family); chosen.append(n)
            combined.update({k:v for k,v in configs()[n].items() if v != base[k]})
            if len(chosen) == 3:
                break
        # The combined run is still a controlled experiment if no individual clears the gate.
        write_json(RESULTS/"combination_rule.json", {"control_f1": control, "minimum_gain": .001,
                   "selected_individuals": chosen, "config": combined})
        config_path = RESULTS/"combined_config.json"
        write_json(config_path, combined)
        run("combined_resnet50", a.workdir, config_path)
        for model in ("mobilenetv2", "efficientnetb0"):
            config_path = RESULTS/("combined_"+model+"_config.json")
            write_json(config_path, {**combined, "model": model})
            run("combined_"+model, a.workdir, config_path)


if __name__ == "__main__":
    main()
