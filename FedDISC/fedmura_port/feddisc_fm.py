"""FedDISC on FedMURA's federated protocol, features and metrics.

The FedDISC upload trains in separate scripts (hard-coded checkpoint paths, 3 clients that each lack
one modality, models picked by their test accuracy). This module runs its four stages in one process
per (missing rate, fold, seed), on the clients, modality assignment and test protocol of FedMURA:

1. **extractor** (``train_state 0``): every client trains the original ``single_client`` model of
   its modality pattern; FedAvg. Its ``proj_l / proj_a / proj_v`` become the frozen projections
   of the later stages.
2. **pseudo** (``train_state -1``): one ``single_client`` per modality pattern (l, v, a, lv, la, va),
   federated over the clients that own that pattern; it gives the pseudo-label condition of the
   diffusion models from whatever modalities an utterance has.
3. **generator** (``train_state 1``): the three conditional DDIM UNets ``score_l_va``,
   ``score_v_la``, ``score_a_lv`` on the projected features scaled to [-1, 1]; the UNet of
   modality m is trained by the clients that own m, FedAvg over them.
4. **classifier** (``train_state 2``): ``FedDISC_train_class``: a missing modality is replaced by
   its DDIM sample plus the "missing" prompt, a present one gets the "not missing" prompt; MulT
   cross-modal transformers; the transformers and the output layers are averaged over all clients,
   the prompts stay local.

Changes to the upload (see README_FEDMURA.md): no test labels in the generation condition, no test-
set model selection, per-modality averaging over owners, and the generated features of the
training data are sampled once per client.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import statistics
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compat import FEDDISC_ROOT, FedDISC_train_class, GaussianDiffusion, UNetModel, single_client

from masa_hm.config import MODALITIES, ExperimentConfig  # noqa: E402
from masa_hm.data import FeatureStore, assign_modalities, drop_modalities, load_fold, load_manifest  # noqa: E402
from masa_hm.data import missing_rate as owned_missing_rate  # noqa: E402
from masa_hm.evaluation import CLASS_METRICS, SENTIMENT_METRICS, classification_metrics, sentiment_metrics  # noqa: E402
from masa_hm.utils import seed_everything  # noqa: E402

# FedDISC letters: l = text, a = audio, v = video. ``multi_type`` codes of the upload:
PATTERN_CODE = {
    frozenset({"text"}): 0, frozenset({"video"}): 1, frozenset({"audio"}): 2,
    frozenset({"text", "video"}): 3, frozenset({"text", "audio"}): 4, frozenset({"audio", "video"}): 5,
    frozenset(MODALITIES): 6,
}
PARTIAL_PATTERNS = [p for p, code in sorted(PATTERN_CODE.items(), key=lambda kv: kv[1]) if code < 6]
PROJ = {"text": "proj_l", "audio": "proj_a", "video": "proj_v"}
GENERATOR = {"text": "score_l_va", "video": "score_v_la", "audio": "score_a_lv"}
PROMPT_MISSING = {"text": "promptl_m", "audio": "prompta_m", "video": "promptv_m"}
PROMPT_PRESENT = {"text": "promptl_nm", "audio": "prompta_nm", "video": "promptv_nm"}
SHARED_LAYERS = ("trans_l_with_a", "trans_l_with_v", "trans_l_mem", "trans_a_with_v", "trans_a_with_l",
                 "trans_a_mem", "trans_v_with_a", "trans_v_with_l", "trans_v_mem", "proj1_3", "proj2_3",
                 "out_layer_3")  # aggregate_models_class of the upload

# FedDISC/config/config.json, ``disc`` (iemocap4 for IEMOCAP, mosei for CMU-MOSEI).
HPARAMS = {
    "iemocap": dict(dst_feature_dim_nheads=[32, 8, 48], nlevels=4, attn_dropout=0.2, attn_dropout_a=0.5,
                    attn_dropout_v=0.2, relu_dropout=0.0, embed_dropout=0.2, res_dropout=0.0, output_dropout=0.5,
                    text_dropout=0.5, gru_droupout=0.5, grad_clip=1.0, learning_rate=0.0005, temperature=0.2,
                    patience=5, batch_dialogues=8),
    "mosei": dict(dst_feature_dim_nheads=[32, 8, 48], nlevels=6, attn_dropout=0.0, attn_dropout_a=0.2,
                  attn_dropout_v=0.2, relu_dropout=0.2, embed_dropout=0.2, res_dropout=0.2, output_dropout=0.5,
                  text_dropout=0.0, gru_droupout=0.2, grad_clip=0.6, learning_rate=0.001, temperature=1.0,
                  patience=5, batch_dialogues=16),
}
DDIM_CHUNK = 512


@dataclass(frozen=True)
class Schedule:
    """Rounds of each stage (the upload: extractor_epoch 50, generator_epoch 250, train_all_epoch 100,
    local_epoch 1; the pseudo models are trained like the extractor)."""
    extractor_rounds: int = 50
    pseudo_rounds: int = 50
    generator_rounds: int = 250
    classifier_rounds: int = 100
    local_epochs: int = 1
    batch_dialogues: int | None = None   # None: the dataset's value (a batch = this many dialogues / videos)
    test_condition: str = "predicted"    # predicted | label (the upload: leaks the test label)


class Args(dict):
    """The EasyDict ``args`` the original model classes read."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


# ------------------------------------------------------------------ data
@dataclass
class Data:
    x: dict[str, torch.Tensor]      # pooled utterance vectors [N, d] (device)
    present: torch.Tensor           # [N, 3] bool, MODALITIES order: the utterance has the modality
    label: torch.Tensor             # [N] long
    score: torch.Tensor | None      # [N] float64 sentiment (CMU-MOSEI)
    dialogue: list[str]
    row: dict[str, int]
    dims: dict[str, int]


def pooled_data(config: ExperimentConfig, device: torch.device) -> Data:
    """FedMURA's frozen frame features (``FeatureStore``: mmap, the same speaker normalization),
    mean-pooled over the valid frames: FedDISC classifies utterance-level vectors. Cached."""
    records = load_manifest(config.data.manifest)
    key = hashlib.sha1(json.dumps([str(Path(config.data.features_dir).resolve()), config.data.manifest,
                                   list(config.data.speaker_normalization), len(records)]).encode()).hexdigest()[:12]
    cache = FEDDISC_ROOT / "cache" / f"pooled_{config.data.dataset}_{key}.pt"
    ids = [r.utterance_id for r in records]
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        if payload["ids"] != ids:
            raise ValueError(f"{cache} does not match the manifest; delete it")
    else:
        store = FeatureStore(config.data.features_dir, records, config.data.speaker_normalization)
        if store.ids != ids:
            raise ValueError("FeatureStore order differs from the manifest")
        payload = {"ids": ids}
        for m in MODALITIES:
            seq, mask = store.tensors[m]["seq"], store.tensors[m]["mask"]
            pooled = []
            for start in range(0, len(ids), 512):
                s, k = seq[start:start + 512].float(), mask[start:start + 512].float()
                pooled.append((s * k.unsqueeze(-1)).sum(1) / k.sum(1, keepdim=True).clamp_min(1.0))
            payload[m] = torch.cat(pooled)
            payload[f"{m}_present"] = mask.any(1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache)
    scores = [r.sentiment for r in records]
    return Data(
        x={m: payload[m].to(device) for m in MODALITIES},
        present=torch.stack([payload[f"{m}_present"] for m in MODALITIES], 1).to(device),
        label=torch.tensor([r.label for r in records], dtype=torch.long, device=device),
        score=(torch.tensor(scores, dtype=torch.float64) if all(s is not None for s in scores) else None),
        dialogue=[r.dialogue_id for r in records],
        row={u: k for k, u in enumerate(ids)},
        dims={m: int(payload[m].shape[1]) for m in MODALITIES},
    )


def owned_mask(modalities: tuple[str, ...] | frozenset, device: torch.device) -> torch.Tensor:
    return torch.tensor([m in modalities for m in MODALITIES], dtype=torch.bool, device=device)


@dataclass
class Client:
    cid: str
    owned: tuple[str, ...]
    train: torch.Tensor     # rows
    val: torch.Tensor
    offset: int


def dialogue_batches(data: Data, rows: torch.Tensor, per_batch: int, generator: torch.Generator) -> list[torch.Tensor]:
    """The upload batches whole dialogues (IEMOCAP) / videos (CMU-MOSEI) and flattens their
    utterances: shuffled groups of ``per_batch`` dialogues."""
    groups: dict[str, list[int]] = {}
    for r in rows.tolist():
        groups.setdefault(data.dialogue[r], []).append(r)
    keys = sorted(groups)
    order = torch.randperm(len(keys), generator=generator).tolist()
    batches = []
    for start in range(0, len(order), per_batch):
        chunk = [r for k in order[start:start + per_batch] for r in groups[keys[k]]]
        batches.append(torch.tensor(chunk, dtype=torch.long, device=rows.device))
    return batches


def inputs(data: Data, rows: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(text, audio, video) as the upload feeds them: [N, 1, d], a missing modality zeroed."""
    out = {m: (data.x[m][rows] * present[:, k:k + 1]).unsqueeze(1) for k, m in enumerate(MODALITIES)}
    return out["text"], out["audio"], out["video"]


# ------------------------------------------------------------------ federated helpers
@dataclass
class Member:
    """One client's copy of a federated model."""
    key: str
    model: nn.Module
    rows: torch.Tensor
    optimizer: torch.optim.Optimizer
    scheduler: Any
    present: torch.Tensor | None = None
    used: set[str] = field(default_factory=set)


def average_into(members: list[Member], names: Callable[[Member], set[str]] | None = None) -> int:
    """Unweighted mean of every parameter over the members that used it (the upload averages
    unweighted); every member gets the result. Returns the parameters exchanged (upload + download)."""
    states = [dict(m.model.named_parameters()) for m in members]
    exchanged = 0
    with torch.no_grad():
        for name in states[0]:
            users = [s[name] for m, s in zip(members, states) if name in (names(m) if names else m.used)]
            if not users:
                continue
            mean = torch.stack([u.detach() for u in users]).mean(0)
            for s in states:
                s[name].copy_(mean)
            exchanged += mean.numel() * (len(users) + len(members))
    return exchanged


def scheduler_for(optimizer: torch.optim.Optimizer, patience: int) -> Any:
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=patience)


def train_classifier_epoch(member: Member, data: Data, args: Args, per_batch: int, generator: torch.Generator,
                           forward: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]) -> float:
    member.model.train()
    total, steps = 0.0, 0
    for rows in dialogue_batches(data, member.rows, per_batch, generator):
        present = member.present.expand(len(rows), -1) if len(member.present) == 1 else member.present[rows]
        member.optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(forward(member.model, rows, present), data.label[rows])
        loss.backward()
        for name, p in member.model.named_parameters():
            if p.grad is not None:
                member.used.add(name)
        nn.utils.clip_grad_value_([p for p in member.model.parameters() if p.requires_grad], args.grad_clip)
        member.optimizer.step()
        total += float(loss.detach())
        steps += 1
    loss = total / max(1, steps)
    member.scheduler.step(loss)
    return loss


def single_forward(model: nn.Module, rows: torch.Tensor, present: torch.Tensor, data: Data) -> torch.Tensor:
    return model(*inputs(data, rows, present))["M"]


# ------------------------------------------------------------------ classifier (stage 4)
def classifier_logits(model: nn.Module, data: Data, rows: torch.Tensor, present: torch.Tensor,
                      generated: dict[str, torch.Tensor]) -> torch.Tensor:
    """``FedDISC_train_class.forward`` for utterances with any mix of present modalities: a missing
    modality is its DDIM sample (``generated``, already rescaled) + the missing prompt, a present one
    its projection + the present prompt; the rest of the forward is the upload's."""
    text, audio, video = inputs(data, rows, present)
    projected = {"text": model.proj_l(text), "audio": model.proj_a(audio), "video": model.proj_v(video)}
    h = {}
    for k, m in enumerate(MODALITIES):
        keep = present[:, k].view(-1, 1, 1)
        missing = generated[m][rows] if m in generated else torch.zeros_like(projected[m])
        h[m] = torch.where(keep, projected[m] + getattr(model, PROMPT_PRESENT[m]),
                           missing + getattr(model, PROMPT_MISSING[m]))
    proj_x_l, proj_x_a, proj_x_v = (h[m].permute(2, 0, 1) for m in ("text", "audio", "video"))

    h_ls = model.trans_l_mem(torch.cat([model.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a),
                                        model.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)], dim=2))
    h_ls = h_ls[0] if isinstance(h_ls, tuple) else h_ls
    h_as = model.trans_a_mem(torch.cat([model.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l),
                                        model.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)], dim=2))
    h_as = h_as[0] if isinstance(h_as, tuple) else h_as
    h_vs = model.trans_v_mem(torch.cat([model.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l),
                                        model.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)], dim=2))
    h_vs = h_vs[0] if isinstance(h_vs, tuple) else h_vs
    last_hs = torch.cat([h_ls[-1], h_as[-1], h_vs[-1]], dim=1)
    last_hs_proj = model.proj2_3(F.dropout(F.relu(model.proj1_3(last_hs), inplace=True), p=model.output_dropout,
                                           training=model.training))
    return model.out_layer_3(last_hs_proj + last_hs)


class FedDISC:
    """One (fold, seed) run."""

    def __init__(self, config: ExperimentConfig, data: Data, schedule: Schedule, test_session: int, seed: int,
                 device: torch.device, log: Callable[[str], None] = print) -> None:
        self.config, self.data, self.schedule, self.device, self.log = config, data, schedule, device, log
        self.seed, self.test_session = seed, test_session
        hp = HPARAMS[config.data.dataset]
        self.per_batch = schedule.batch_dialogues or hp["batch_dialogues"]
        self.classes = config.model.num_classes
        self.args = Args(use_bert=False, use_finetune=False, transformers="bert", pretrained="",
                         feature_dims=[data.dims["text"], data.dims["audio"], data.dims["video"]],
                         seq_lens=[50, 50, 50], attn_mask=True, num_classes=self.classes,
                         train_mode="classification", diffusion_model="ddim",
                         l_max_min=[1.0, -1.0], v_max_min=[1.0, -1.0], a_max_min=[1.0, -1.0], **hp)
        self.temperature = hp["temperature"]
        self.length = hp["dst_feature_dim_nheads"][2]
        self.channels = hp["dst_feature_dim_nheads"][0]
        fold = load_fold(config, test_session)
        client_ids = sorted(fold["clients"])
        self.owned = assign_modalities(config, client_ids, seed, test_session)
        row = data.row
        self.clients = [Client(c, self.owned[c],
                               torch.tensor([row[u] for u in fold["clients"][c]["train_labeled"]], device=device),
                               torch.tensor([row[u] for u in fold["clients"][c]["val"]], device=device), k)
                        for k, c in enumerate(client_ids)]
        self.test = torch.tensor([row[u] for u in fold["test"]], device=device)
        self.diffusion = GaussianDiffusion(timesteps=1000)
        self.communication: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []

    # -------------------------------------------------------------- utilities
    def rng(self, *parts: int) -> torch.Generator:
        return torch.Generator().manual_seed(hash((self.seed, self.test_session, *parts)) % (2 ** 31))

    def client_present(self, client: Client, rows: torch.Tensor) -> torch.Tensor:
        return self.data.present[rows] & owned_mask(client.owned, self.device)

    def count(self, stage: str, parameters: int) -> None:
        self.communication[stage] = self.communication.get(stage, 0.0) + parameters * 4 / 1e9  # GB, float32

    def new_single(self, pattern: frozenset) -> nn.Module:
        return single_client(self.args, multi_type=PATTERN_CODE[pattern]).to(self.device)

    def optimizer(self, model: nn.Module, kind: str) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        lr = self.args.learning_rate
        return torch.optim.Adam(params, lr=lr) if kind == "adam" else torch.optim.AdamW(params, lr=lr)

    def condition(self, pseudo: torch.Tensor | None, onehot: torch.Tensor | None) -> torch.Tensor:
        """softmax((softmax(pseudo / T) + onehot) / T), the upload's ``condition_mix``."""
        mix = 0.0
        if pseudo is not None:
            mix = F.softmax(pseudo / self.temperature, dim=1)
        if onehot is not None:
            mix = mix + onehot
        return F.softmax(mix / self.temperature, dim=1)

    # -------------------------------------------------------------- stage 1 + 2
    def federate(self, stage: str, members: list[Member], rounds: int) -> None:
        for round_index in range(rounds):
            losses = []
            for member in members:
                for epoch in range(self.schedule.local_epochs):
                    losses.append(train_classifier_epoch(
                        member, self.data, self.args, self.per_batch,
                        self.rng(zlib.crc32(stage.encode()), round_index, epoch, zlib.crc32(member.key.encode())),
                        lambda model, rows, present: single_forward(model, rows, present, self.data)))
            self.count(stage, average_into(members))
            if (round_index + 1) % 10 == 0 or round_index + 1 == rounds:
                self.log(f"  {stage} round {round_index + 1}/{rounds} | train loss {np.mean(losses):.4f}")

    def train_extractor(self) -> dict[str, dict[str, torch.Tensor]]:
        """Stage 1: returns the averaged ``proj_l / proj_a / proj_v``."""
        members = []
        for client in self.clients:
            pattern = frozenset(client.owned)
            rows = client.train[(self.data.present[client.train] | ~owned_mask(pattern, self.device)).all(1)]
            model = self.new_single(pattern)
            optimizer = self.optimizer(model, "adam")
            members.append(Member(client.cid, model, rows, optimizer, scheduler_for(optimizer, self.args.patience),
                                  present=owned_mask(pattern, self.device).unsqueeze(0)))
        self.federate("extractor", members, self.schedule.extractor_rounds)
        projections = {}
        for m in MODALITIES:
            owner = next(member for member, c in zip(members, self.clients) if m in c.owned)
            projections[m] = {k: v.detach().clone() for k, v in getattr(owner.model, PROJ[m]).state_dict().items()}
        return projections

    def train_pseudo(self) -> dict[frozenset, nn.Module]:
        """Stage 2: one pseudo-label model per partial modality pattern, over the clients owning it."""
        models = {}
        for pattern in PARTIAL_PATTERNS:
            mask = owned_mask(pattern, self.device)
            members = []
            for client in self.clients:
                if not pattern <= set(client.owned):
                    continue
                rows = client.train[self.data.present[client.train][:, mask].all(1)]
                if len(rows) == 0:
                    continue
                model = self.new_single(pattern)
                optimizer = self.optimizer(model, "adam")
                members.append(Member(f"{client.cid}:{PATTERN_CODE[pattern]}", model, rows, optimizer,
                                      scheduler_for(optimizer, self.args.patience), present=mask.unsqueeze(0)))
            if not members:
                self.log(f"  pseudo {sorted(pattern)}: no client owns it")
                continue
            self.log(f"  pseudo {sorted(pattern)}: {len(members)} clients")
            self.federate("pseudo", members, self.schedule.pseudo_rounds)
            models[pattern] = members[0].model.eval()
        return models

    @torch.no_grad()
    def pseudo_logits(self, pseudo: dict[frozenset, nn.Module], rows: torch.Tensor,
                      present: torch.Tensor) -> torch.Tensor | None:
        """Pseudo-label logits of each utterance from its present modalities (the pattern's model; a
        pattern nobody trained falls back to the mean of its largest trained sub-patterns). None where
        an utterance has no modality; NaN rows for all-present utterances (no condition needed)."""
        out = torch.full((len(rows), self.classes), float("nan"), device=self.device)
        keys = [frozenset(m for k, m in enumerate(MODALITIES) if p[k]) for p in present.tolist()]
        for pattern in set(keys):
            if not pattern or pattern == frozenset(MODALITIES):
                continue
            index = torch.tensor([i for i, k in enumerate(keys) if k == pattern], device=self.device)
            candidates = [pattern] if pattern in pseudo else []
            if not candidates:
                subsets = [p for p in pseudo if p < pattern]
                size = max((len(p) for p in subsets), default=0)
                candidates = [p for p in subsets if len(p) == size]
            if not candidates:
                continue
            mask = present[index]
            logits = torch.stack([single_forward(pseudo[p], rows[index], mask & owned_mask(p, self.device), self.data)
                                  for p in candidates]).mean(0)
            out[index] = logits
        return out

    # -------------------------------------------------------------- stage 3
    def projector(self, projections: dict[str, dict[str, torch.Tensor]]) -> nn.Module:
        holder = nn.Module()
        template = self.new_single(frozenset(MODALITIES))
        for m in MODALITIES:
            module = getattr(template, PROJ[m])
            module.load_state_dict(projections[m])
            module.requires_grad_(False)
            holder.add_module(PROJ[m], module)
        return holder.eval()

    @torch.no_grad()
    def project(self, projector: nn.Module, rows: torch.Tensor, modality: str) -> torch.Tensor:
        return getattr(projector, PROJ[modality])(self.data.x[modality][rows].unsqueeze(1))

    @torch.no_grad()
    def ranges(self, projector: nn.Module) -> dict[str, tuple[float, float]]:
        """Min / max of each projected modality over its owners' training utterances (each client
        sends two numbers per modality); the upload hard-codes these (``l_max_min`` ...)."""
        out = {}
        for k, m in enumerate(MODALITIES):
            low, high = math.inf, -math.inf
            for client in self.clients:
                if m not in client.owned:
                    continue
                rows = client.train[self.data.present[client.train][:, k]]
                if len(rows):
                    z = self.project(projector, rows, m)
                    low, high = min(low, float(z.min())), max(high, float(z.max()))
            out[m] = (low, high)
        return out

    def train_generators(self, projector: nn.Module, pseudo: dict[frozenset, nn.Module],
                         ranges: dict[str, tuple[float, float]]) -> dict[str, nn.Module]:
        """Stage 3: the UNet of modality m, on its owners' utterances with m, conditioned on the
        pseudo-labels of the utterance's other modalities and its label."""
        members: dict[str, list[Member]] = {m: [] for m in MODALITIES}
        client_units = []
        for client in self.clients:
            units = {m: UNetModel(label_num=self.classes).to(self.device) for m in client.owned}
            params = [p for u in units.values() for p in u.parameters()]
            optimizer = torch.optim.AdamW(params, lr=self.args.learning_rate)
            scheduler = scheduler_for(optimizer, self.args.patience)
            client_units.append((client, units, optimizer, scheduler))
            for m, unit in units.items():
                members[m].append(Member(client.cid, unit, client.train, optimizer, scheduler,
                                         used={n for n, _ in unit.named_parameters()}))
        for m in MODALITIES:  # one initialization per UNet
            if members[m]:
                state = members[m][0].model.state_dict()
                for member in members[m][1:]:
                    member.model.load_state_dict(state)
        rounds = self.schedule.generator_rounds
        for round_index in range(rounds):
            losses = []
            for client, units, optimizer, scheduler in client_units:
                for epoch in range(self.schedule.local_epochs):
                    total, steps = 0.0, 0
                    for rows in dialogue_batches(self.data, client.train, self.per_batch,
                                                 self.rng(31, round_index, epoch, client.offset)):
                        present = self.client_present(client, rows)
                        optimizer.zero_grad(set_to_none=True)
                        loss = 0.0
                        for m, unit in units.items():
                            k = MODALITIES.index(m)
                            keep = present[:, k]
                            if not bool(keep.any()):
                                continue
                            sub, others = rows[keep], present[keep].clone()
                            others[:, k] = False
                            low, high = ranges[m]
                            x0 = 2 * (self.project(projector, sub, m) - low) / (high - low) - 1
                            pseudo_logits = self.pseudo_logits(pseudo, sub, others)
                            onehot = F.one_hot(self.data.label[sub], self.classes).float()
                            cond = self.condition(None, onehot)
                            has = ~torch.isnan(pseudo_logits).any(1)
                            if bool(has.any()):
                                cond[has] = self.condition(pseudo_logits[has], onehot[has])
                            t = torch.randint(0, self.diffusion.timesteps, (len(sub),), device=self.device)
                            loss = loss + self.diffusion.train_losses(unit, x0, t, cond)
                        if not torch.is_tensor(loss):
                            continue
                        loss.backward()
                        nn.utils.clip_grad_value_([p for u in units.values() for p in u.parameters()],
                                                  self.args.grad_clip)
                        optimizer.step()
                        total += float(loss.detach())
                        steps += 1
                    scheduler.step(total / max(1, steps))
                    losses.append(total / max(1, steps))
            for m in MODALITIES:
                if members[m]:
                    self.count("generator", average_into(members[m]))
            if (round_index + 1) % 25 == 0 or round_index + 1 == rounds:
                self.log(f"  generator round {round_index + 1}/{rounds} | diffusion loss {np.mean(losses):.4f}")
        return {m: members[m][0].model.eval() for m in MODALITIES if members[m]}

    @torch.no_grad()
    def generate(self, generators: dict[str, nn.Module], ranges: dict[str, tuple[float, float]], rows: torch.Tensor,
                 present: torch.Tensor, cond: torch.Tensor) -> dict[str, torch.Tensor]:
        """DDIM samples (50 steps, the upload's ``ddim_sample``) of every missing modality, rescaled;
        a full-size tensor per modality indexed by data row (zeros where nothing was generated)."""
        out = {}
        for k, m in enumerate(MODALITIES):
            missing = ~present[:, k]
            if not bool(missing.any()) or m not in generators:
                continue
            full = torch.zeros(len(self.data.label), self.channels, self.length, device=self.device)
            index = torch.nonzero(missing).squeeze(1)
            low, high = ranges[m]
            for start in range(0, len(index), DDIM_CHUNK):
                part = index[start:start + DDIM_CHUNK]
                sample = self.diffusion.ddim_sample(generators[m], cond[part], self.length, batch_size=len(part),
                                                    channels=self.channels)
                full[rows[part]] = (sample + 1) / 2 * (high - low) + low
            out[m] = full
        return out

    def conditions(self, pseudo: dict[frozenset, nn.Module], rows: torch.Tensor, present: torch.Tensor,
                   use_label: bool) -> torch.Tensor:
        logits = self.pseudo_logits(pseudo, rows, present)
        has = ~torch.isnan(logits).any(1)
        if use_label:
            onehot = F.one_hot(self.data.label[rows], self.classes).float()
        else:  # inference: the pseudo model's own prediction replaces the label
            onehot = F.one_hot(torch.nan_to_num(logits).argmax(1), self.classes).float()
        cond = self.condition(None, onehot)
        if bool(has.any()):
            cond[has] = self.condition(logits[has], onehot[has])
        return cond

    # -------------------------------------------------------------- stage 4
    def template(self, projector: nn.Module, ranges: dict[str, tuple[float, float]]) -> nn.Module:
        model = FedDISC_train_class(self.args, multi_type=6, need_tsne=0)
        for name in GENERATOR.values():  # the frozen generators live once, in ``generators``
            delattr(model, name)
        for m in MODALITIES:
            getattr(model, PROJ[m]).load_state_dict(getattr(projector, PROJ[m]).state_dict())
            getattr(model, PROJ[m]).requires_grad_(False)
        (model.l_min, model.l_max), (model.a_min, model.a_max), (model.v_min, model.v_max) = (
            ranges["text"], ranges["audio"], ranges["video"])
        return model.to(self.device)

    def run(self) -> dict[str, Any]:
        timings = {}
        started = time.perf_counter()
        self.log(f"owned: { {c.cid: list(c.owned) for c in self.clients} }")
        projections = self.train_extractor()
        timings["extractor"] = time.perf_counter() - started
        pseudo = self.train_pseudo()
        timings["pseudo"] = time.perf_counter() - started - sum(timings.values())
        projector = self.projector(projections)
        ranges = self.ranges(projector)
        generators = self.train_generators(projector, pseudo, ranges)
        timings["generator"] = time.perf_counter() - started - sum(timings.values())

        template = self.template(projector, ranges)
        members, cache = [], []
        for client in self.clients:
            model = copy.deepcopy(template)
            optimizer = self.optimizer(model, "adamw")
            full_present = torch.zeros(len(self.data.label), 3, dtype=torch.bool, device=self.device)
            for part in (client.train, client.val):
                full_present[part] = self.client_present(client, part)
            present = full_present[client.train]
            generated = self.generate(generators, ranges, client.train, present,
                                      self.conditions(pseudo, client.train, present, True))
            # generated features of the client's training data: sampled once (frozen generator,
            # projections and pseudo models); its val data uses the predicted-label condition.
            val_present = full_present[client.val]
            val_generated = self.generate(generators, ranges, client.val, val_present,
                                          self.conditions(pseudo, client.val, val_present, False))
            members.append(Member(client.cid, model, client.train, optimizer,
                                  scheduler_for(optimizer, self.args.patience), present=full_present))
            cache.append((generated, val_generated))
            # download: the generators of the modalities it lacks and the pseudo model of its pattern
            pattern = frozenset(client.owned)
            self.count("broadcast", sum(p.numel() for m in MODALITIES if m not in client.owned and m in generators
                                        for p in generators[m].parameters())
                       + (sum(p.numel() for p in pseudo[pattern].parameters()) if pattern in pseudo else 0))
        shared = lambda member: {n for n in member.used if any(layer in n for layer in SHARED_LAYERS)}  # noqa: E731
        rounds = self.schedule.classifier_rounds
        test_present_nat = self.data.present[self.test]
        test_generated = self.generate(generators, ranges, self.test, test_present_nat,
                                       self.conditions(pseudo, self.test, test_present_nat,
                                                       self.schedule.test_condition == "label"))
        for round_index in range(rounds):
            losses = []
            for member, (generated, _) in zip(members, cache):
                for epoch in range(self.schedule.local_epochs):
                    losses.append(train_classifier_epoch(
                        member, self.data, self.args, self.per_batch, self.rng(53, round_index, epoch, len(losses)),
                        lambda model, rows, present, g=generated: classifier_logits(model, self.data, rows, present, g)))
            self.count("classifier", average_into(members, shared))
            record = {"round": round_index + 1, "train_loss": float(np.mean(losses))}
            if (round_index + 1) % 10 == 0 or round_index + 1 == rounds:
                record.update(self.scores("val", [(m.model, m.present[c.val], c.val, v)
                                                         for m, c, (_, v) in zip(members, self.clients, cache)]))
                glob = self.global_model(members)
                record.update(self.scores("test_mr00_monitor", [(glob, test_present_nat, self.test, test_generated)]))
                self.log(f"  classifier round {round_index + 1}/{rounds} | loss {record['train_loss']:.4f} | "
                         f"val WF1 {record['val_client_weighted_f1']:.3f} | test mr0 WF1 "
                         f"{record['test_mr00_monitor_client_weighted_f1']:.3f}")
            self.history.append(record)
        timings["classifier"] = time.perf_counter() - started - sum(timings.values())

        final = {}
        final.update(self.scores("val", [(m.model, m.present[c.val], c.val, v)
                                                for m, c, (_, v) in zip(members, self.clients, cache)]))
        # each client's model on the test utterances, with the modalities it owns
        per_client = []
        for member, client in zip(members, self.clients):
            present = self.client_present(client, self.test)
            generated = self.generate(generators, ranges, self.test, present,
                                      self.conditions(pseudo, self.test, present, self.schedule.test_condition == "label"))
            per_client.append((member.model, present, self.test, generated))
        final.update(self.scores("test", per_client))
        glob = self.global_model(members)
        available = [tuple(m for k, m in enumerate(MODALITIES) if p[k]) for p in test_present_nat.tolist()]
        for rate in self.config.modalities.test_missing_rates:
            tag = f"test_mr{round(rate * 100):02d}"
            rng = random.Random(f"test_missing:{self.config.modalities.test_missing_seed}:{self.test_session}")
            kept, achieved = drop_modalities(available, rate, rng)
            present = torch.tensor([[m in k for m in MODALITIES] for k in kept], dtype=torch.bool, device=self.device)
            generated = self.generate(generators, ranges, self.test, present,
                                      self.conditions(pseudo, self.test, present, self.schedule.test_condition == "label"))
            scores = self.scores(tag, [(glob, present, self.test, generated)])
            final.update({k.replace(f"{tag}_client_", f"{tag}_"): v for k, v in scores.items()})
            final[f"{tag}_rate"] = achieved
        timings["evaluation"] = time.perf_counter() - started - sum(timings.values())
        self.final_state = {"global": glob.state_dict(), "generators": {m: g.state_dict() for m, g in generators.items()},
                            "pseudo": {"".join(sorted(p)): mod.state_dict() for p, mod in pseudo.items()},
                            "ranges": ranges}
        return {"final": final, "history": self.history, "seconds": timings,
                "communication_gb": {**self.communication, "total": sum(self.communication.values())},
                "modality_assignment": {c.cid: list(c.owned) for c in self.clients},
                "missing_rate": owned_missing_rate(self.owned),
                "parameters": {"classifier_trainable": sum(p.numel() for p in members[0].model.parameters()
                                                           if p.requires_grad),
                               "unet": sum(p.numel() for p in next(iter(generators.values())).parameters())}}

    def global_model(self, members: list[Member]) -> nn.Module:
        """Shared layers (identical after averaging) and each prompt averaged over the clients that
        used it (a prompt nobody used keeps its zero initialization)."""
        glob = copy.deepcopy(members[0].model)
        with torch.no_grad():
            for name, p in glob.named_parameters():
                if any(layer in name for layer in SHARED_LAYERS):
                    continue
                users = [dict(m.model.named_parameters())[name] for m in members if name in m.used]
                if users:
                    p.copy_(torch.stack(users).mean(0))
        return glob.eval()

    @torch.no_grad()
    def scores(self, prefix: str, items: list[tuple[nn.Module, torch.Tensor, torch.Tensor, dict]]) -> dict[str, float]:
        """FedMURA's metrics (``classification_metrics``; CMU-MOSEI: + ``sentiment_metrics`` of the
        expected score) per item, then the mean over items (``<prefix>_client_*``)."""
        per = []
        for model, present, rows, generated in items:
            model.eval()
            logits = torch.cat([classifier_logits(model, self.data, rows[s:s + 512], present[s:s + 512], generated)
                                for s in range(0, len(rows), 512)])
            probabilities = logits.softmax(-1)
            predictions = probabilities.argmax(-1).cpu().tolist()
            targets = self.data.label[rows].cpu().tolist()
            metrics = classification_metrics(targets, predictions, self.classes)
            if self.data.score is not None:
                levels = torch.arange(self.classes, device=self.device) - self.classes // 2
                expected = (probabilities * levels).sum(-1).cpu().tolist()
                metrics.update(sentiment_metrics(self.data.score[rows.cpu()].tolist(), expected, predictions))
            per.append(metrics)
        names = [m for m in (*CLASS_METRICS, *SENTIMENT_METRICS) if m in per[0]]
        return {f"{prefix}_client_{m}": float(np.mean([p[m] for p in per])) for m in names}


def run_one(config: ExperimentConfig, data: Data, schedule: Schedule, test_session: int, seed: int, output: Path,
            device: torch.device) -> dict[str, Any]:
    seed_everything(seed, config.deterministic)
    output.mkdir(parents=True, exist_ok=True)
    log_file = (output / "train.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[fold {test_session} | seed {seed}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    run = FedDISC(config, data, schedule, test_session, seed, device, log)
    result = run.run()
    result.update({"status": "completed", "algorithm": "feddisc", "test_session": test_session, "seed": seed,
                   "schedule": schedule.__dict__, "hparams": HPARAMS[config.data.dataset]})
    torch.save(run.final_state, output / "final.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log_file.close()
    return result


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for r in runs for k in r["final"]})
    stats = {}
    for k in keys:
        values = [r["final"][k] for r in runs if k in r["final"]]
        stats[k] = {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "n": len(values)}
    return {"runs": [{"test_session": r["test_session"], "seed": r["seed"], "missing_rate": r["missing_rate"],
                      "communication_gb": r["communication_gb"]["total"]} for r in runs],
            "mean_over_runs": stats}
