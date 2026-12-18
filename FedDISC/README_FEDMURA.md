# FedDISC on FedMURA's protocol

`fedmura_port/` runs FedDISC (github.com/wdqdp/FedDISC) on the same data, clients and metrics as
FedMURA. Its numbers can go in the same tables as FedAvg, FedProx, SCAFFOLD, PEPSY and FedMURA.
The original files are unchanged. The only addition outside `fedmura_port/` is
`trains/subNets/transformers_encoder/`, which the upload is missing.

## Running

```bash
cd ~/FedDISC/FedDISC
PY=~/.venvs/feddisc/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8

$PY -m fedmura_port.run --config ~/FedMURA/configs/iemocap_hm_feduaf.yaml --missing-rate 0.5 \
    --name feddisc_iemocap_mr50_s3        # 5 folds x 3 seeds
$PY -m fedmura_port.run --config ~/FedMURA/configs/mosei_hm_feduaf.yaml --missing-rate 0 \
    --name feddisc_mosei_mr00_s3          # 1 fold x 3 seeds
```

- **Outputs:** `outputs_fedmura/<name>/fold_session<F>/seed_<S>/` holds `metrics.json`, `train.log`
  and `final.pt`. The runs together give `outputs_fedmura/<name>/summary.json`.
- **Resuming:** a finished (fold, seed) is skipped, so rerunning the command continues where it
  stopped.
- **Naming:** use a new `--name` for every variant.
- **Flags:**
  - `--extractor-rounds`, `--pseudo-rounds`, `--generator-rounds`, `--classifier-rounds`
    (defaults 50 / 50 / 250 / 100)
  - `--local-epochs` (default 1)
  - `--batch-dialogues` (default 8 for IEMOCAP, 16 for CMU-MOSEI)
  - `--test-condition predicted|label`
  - `--folds`, `--seeds`

**Environment:** `~/.venvs/feddisc` reuses the packages of `~/.venvs/masa-hm` through a `.pth` file
and adds only `einops` and `einops-exts`.

## Shared with FedMURA

| | |
|---|---|
| Features | `~/FedMURA/features/<dataset>`, read with FedMURA's `FeatureStore` (same speaker normalization), then mean-pooled over valid frames. FedDISC works on utterance vectors. The pooled vectors are cached in `cache/`. |
| Clients and splits | FedMURA's fold files: IEMOCAP session-LOSO with 8 speaker clients; CMU-MOSEI with 10 video-disjoint clients and the official test split. |
| Client modalities | FedMURA's `assign_modalities` (same seed and draw; checked against FedMURA's `modality_assignment.json`). |
| Test | The final model only. `test_client_*` is each client's model on the test utterances with the modalities it owns. `test_mrXX_*` is the global model under FedMURA's `drop_modalities` with rng `test_missing:2026:<fold>`. |
| Metrics | FedMURA's `classification_metrics`, and on CMU-MOSEI also `sentiment_metrics` (7 classes; the score is the expected value). |

## FedDISC stages (one process per fold and seed)

1. **Extractor** (`train_state 0`): each client trains the original `single_client` model of its
   modality pattern, combined with FedAvg. Its `proj_l / proj_a / proj_v` are then frozen.
2. **Pseudo** (`train_state -1`): one `single_client` per pattern (l, v, a, lv, la, va), federated
   over the clients that own that pattern.
3. **Generator** (`train_state 1`): the three conditional DDIM UNets (`score_l_va`, `score_v_la`,
   `score_a_lv`; 16.4M parameters each).
   - They model the projected features scaled to [-1, 1].
   - The UNet of modality m is trained by the clients that own m.
   - The condition is `softmax((softmax(pseudo/T) + onehot(label)) / T)`, where `pseudo` comes
     from the utterance's other modalities.
4. **Classifier** (`train_state 2`, `FedDISC_train_class`):
   - A missing modality is replaced by its DDIM sample (50 steps) plus the "missing" prompt.
   - A present modality gets the "present" prompt.
   - MulT cross-modal transformers follow.
   - The transformers and `proj1_3 / proj2_3 / out_layer_3` are averaged over all clients, as in
     `aggregate_models_class`. The prompts stay local; the global model averages them over the
     clients that used each one.

The hyperparameters come from the upload's `config/config.json` (`disc`: `iemocap4` for IEMOCAP,
`mosei` for CMU-MOSEI): learning rate, dropouts, layers, temperature, grad-clip value, Adam/AdamW,
ReduceLROnPlateau, and unweighted averaging.

## Changes to the upload

- **Test labels.** In the upload, the generation condition at test time uses `one_hot(labels)` of
  the test utterances, so the missing modality is generated from the true label.
  - Here, the test condition replaces the true label with the pseudo model's own prediction.
  - `--test-condition label` restores the upload's behaviour, for reference only.
- **Model selection.** The upload keeps each stage's best epoch by test accuracy. Here only the
  final round of every stage is used.
- **Any missing pattern.** The upload fixes 3 clients of type lv / la / va. Here the clients,
  patterns and per-utterance missing modalities come from FedMURA.
  - The classifier forward handles a mix of patterns in one batch.
  - All 6 partial patterns get a pseudo model. A pattern that no client owns falls back to its
    largest trained sub-patterns.
- **Owner-wise averaging.** In the extractor and the UNets, each parameter is averaged over the
  clients that trained it, not over all clients.
- **Generated training features are sampled once.** The upload samples DDIM (50 steps) in every
  training batch. Here, each client samples them once before the classifier stage; the generator,
  projections and pseudo models are frozen by then.
- **Inconsistent and broken code paths.** The two-modality branches of `FedDISC_train_diff` call
  `self.score_l`, which does not exist. The default branch mixes the label into the condition of
  the text UNet only. Here all three UNets use the same mixed condition.
- **Unused imports.** `BertTextEncoder` is not built (`use_bert=False`, the features are
  precomputed). t-SNE, UMAP and the graph pseudo model are not imported (`fedmura_port/compat.py`).
- **Normalization ranges.** The [-1, 1] scaling ranges (`l_max_min`, ...) were hard-coded per
  dataset. Here they are the min / max of the frozen projections over the owners' training data.

## Communication

`metrics.json` records `communication_gb`: parameters sent up and down, as float32, per stage.
The three UNets dominate the total, with about 49M parameters exchanged every generator round.
