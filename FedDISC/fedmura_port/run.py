"""Run FedDISC on a FedMURA config: same features, clients, modality assignment, test protocol, metrics.

    ~/.venvs/feddisc/bin/python -m fedmura_port.run --config ~/FedMURA/configs/iemocap_hm_feduaf.yaml \\
        --missing-rate 0 --name feddisc_iemocap_mr00_s3

Every (fold, seed) writes outputs_fedmura/<name>/fold_session<F>/seed_<S>/{metrics.json, train.log,
final.pt}; a finished run is skipped, so the command resumes. ``summary.json`` holds mean / std over
the runs (the same ``test_client_*`` / ``test_mrXX_*`` keys as FedMURA's ``loso_summary.json``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from .compat import FEDDISC_ROOT, FEDMURA_ROOT
from .feddisc_fm import Schedule, pooled_data, run_one, summarize

from masa_hm.config import load_config, validate_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="a FedMURA config (data paths, folds, seeds, test protocol)")
    parser.add_argument("--name", required=True, help="experiment name (a new one per variant)")
    parser.add_argument("--missing-rate", type=float, default=None, help="client missing rate (default: the config's)")
    parser.add_argument("--seeds", default=None, help="e.g. 2026,2027 (default: the config's seeds)")
    parser.add_argument("--folds", default=None, help="e.g. 1,3 (default: the config's folds)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--extractor-rounds", type=int, default=Schedule.extractor_rounds)
    parser.add_argument("--pseudo-rounds", type=int, default=Schedule.pseudo_rounds)
    parser.add_argument("--generator-rounds", type=int, default=Schedule.generator_rounds)
    parser.add_argument("--classifier-rounds", type=int, default=Schedule.classifier_rounds)
    parser.add_argument("--local-epochs", type=int, default=Schedule.local_epochs)
    parser.add_argument("--batch-dialogues", type=int, default=None,
                        help="dialogues (IEMOCAP) / videos (CMU-MOSEI) per batch (default: the upload's 8 / 16)")
    parser.add_argument("--test-condition", choices=("predicted", "label"), default="predicted",
                        help="label = the upload's behaviour (conditions test generation on the test label)")
    parser.add_argument("--output-root", default=str(FEDDISC_ROOT / "outputs_fedmura"))
    args = parser.parse_args()

    config = load_config(args.config)
    absolute = lambda p: p if Path(p).is_absolute() else str(FEDMURA_ROOT / p)  # noqa: E731
    config = dataclasses.replace(config, data=dataclasses.replace(
        config.data, manifest=absolute(config.data.manifest), features_dir=absolute(config.data.features_dir),
        folds_dir=absolute(config.data.folds_dir)))
    if args.missing_rate is not None:
        config = dataclasses.replace(config, modalities=dataclasses.replace(config.modalities,
                                                                            missing_rate=args.missing_rate))
    if args.seeds:
        config = dataclasses.replace(config, seeds=tuple(int(s) for s in args.seeds.split(",")))
    if args.folds:
        config = dataclasses.replace(config, folds=tuple(int(f) for f in args.folds.split(",")))
    validate_config(config)
    schedule = Schedule(args.extractor_rounds, args.pseudo_rounds, args.generator_rounds, args.classifier_rounds,
                        args.local_epochs, args.batch_dialogues, args.test_condition)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    root = Path(args.output_root) / args.name
    root.mkdir(parents=True, exist_ok=True)
    (root / "run_config.json").write_text(json.dumps({
        "fedmura_config": str(Path(args.config).resolve()), "dataset": config.data.dataset,
        "missing_rate": config.modalities.missing_rate, "seeds": list(config.seeds), "folds": list(config.folds),
        "schedule": dataclasses.asdict(schedule)}, indent=2), encoding="utf-8")
    data = pooled_data(config, device)
    runs = []
    for fold in config.folds:
        for seed in config.seeds:
            output = root / f"fold_session{fold}" / f"seed_{seed}"
            done = output / "metrics.json"
            if done.exists():
                print(f"skip fold {fold} seed {seed}: {done} exists", flush=True)
                runs.append(json.loads(done.read_text(encoding="utf-8")))
                continue
            result = run_one(config, data, schedule, fold, seed, output, device)
            final = result["final"]
            key = "test_client_f1" if "test_client_f1" in final else "test_client_weighted_f1"
            print(f"==> fold {fold} seed {seed} done | {key} {final[key]:.4f} | "
                  f"communication {result['communication_gb']['total']:.2f} GB | seconds {result['seconds']}", flush=True)
            runs.append(result)
            (root / "summary.json").write_text(json.dumps(summarize(runs), indent=2), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(summarize(runs), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
