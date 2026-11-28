"""Load the two registered LW actors and ordered factual inputs on CPU."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from ..env.observation import ActionMasks
from ..models.ca_gat_mappo import ActorTensorBatch
from ..models.factorized_gat_qmix import build_qmix_agent
from ..models.qmix_continuation import source_config, state_digest
from ..models.qmix_trainer import CHECKPOINT_SCHEMA, implementation_fingerprints, validate_checkpoint_contract


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "logs/complexity/cfc-qmix/lw-seed42-v1/d-vs-d-shared-lw-20261124/evaluation_plan.json"
PLAN_SHA256 = "e9e539abc02c0aeec9c73df6b28297237a1a75c0ca72a4a630a6b86919806e79"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class ProbeChunk:
    episode: int
    first_slot: int
    actor: ActorTensorBatch
    contracts: tuple
    bootstrap: torch.Tensor

    @property
    def length(self):
        return self.actor.self_features.shape[1]


def _verified_source(model):
    if model not in {"D", "D-Shared"} or sha256(PLAN) != PLAN_SHA256:
        raise ValueError("Unknown model or changed LW development evaluation plan")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    entry, = (row for row in plan["models"] if row["model"] == model)
    for name, digest in plan["scientific_source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"LW evaluation source differs: {name}")
    receipt = json.loads((ROOT / entry["training_receipt"]).read_text(encoding="utf-8-sig"))
    for name in ("run_id", "seed", "factual_steps", "config_hash", "checkpoint_path", "checkpoint_sha256"):
        if entry[name] != receipt[name]:
            raise ValueError(f"LW training receipt differs: {name}")
    path = Path(entry["checkpoint_path"])
    if (receipt["status"], receipt["model"], path.name, sha256(path)) != (
        "PASS", model, "final.pt", entry["checkpoint_sha256"],
    ):
        raise ValueError("LW archive identity differs from its training receipt")
    key = "d" if model == "D" else "shared"
    evaluated = json.loads((PLAN.parent / "evaluation" / f"{key}_validation.json").read_text(encoding="utf-8"))
    if (evaluated["status"], evaluated["model"], evaluated["checkpoint_sha256"],
            evaluated["source_config_hash"]) != ("PASS", model, entry["checkpoint_sha256"], entry["config_hash"]):
        raise ValueError("LW frozen evaluation receipt differs")
    return entry, path, evaluated["actor_sha256"]


def _selected_chunks(sequences, episodes, spec):
    horizon, width = 500, 32
    expected = [(episode, slot) for episode in range(80) for slot in range(0, horizon, width)]
    keys = [(s["episode"], s["first_slot"]) for s in sequences]
    if keys != expected:
        raise ValueError("LW replay has missing, duplicated or unordered episode chunks")
    result = {episode: [] for episode in episodes}
    for saved in sequences:
        episode, slot = saved["episode"], saved["first_slot"]
        if episode not in result:
            continue
        actor = ActorTensorBatch(**saved["actor"])
        length = min(width, horizon - slot)
        if actor.validate(spec) != (1, length, spec.uav_count):
            raise ValueError("LW replay actor geometry differs")
        starts = torch.zeros_like(actor.episode_starts)
        if slot == 0:
            starts[:, 0] = True
        if not torch.equal(starts, actor.episode_starts):
            raise ValueError("LW replay recurrent reset differs from episode boundary")
        bootstrap = saved["bootstrap"]
        expected_bootstrap = torch.ones(1, length, dtype=torch.bool)
        if slot + length == horizon:
            expected_bootstrap[0, -1] = False
        if bootstrap.dtype != torch.bool or not torch.equal(bootstrap, expected_bootstrap):
            raise ValueError("LW replay bootstrap flags differ from episode boundary")
        contracts, = saved["contracts"]
        masks = tuple(tuple(ActionMasks(**value) for value in step) for step in contracts)
        if (len(masks) != length or any(tuple(mask.uav_id for mask in step) != tuple(range(spec.uav_count))
                                       for step in masks)):
            raise ValueError("LW replay legal contracts lost their time or UAV order")
        result[episode].append(ProbeChunk(episode, slot, actor, (masks,), bootstrap))
    return result


def load_inputs(model, episode_ids):
    """Return the frozen agent, source config, requested complete episodes, and identity.

    Read one archive at a time, with lazy tensor storage. No recorded behavior
    hidden state, target network, optimizer, or replay RNG is used by this probe.
    """
    episodes = tuple(episode_ids)
    if len(set(episodes)) != len(episodes) or any(type(value) is not int or not 0 <= value < 80 for value in episodes):
        raise ValueError("LW training episode IDs must be unique integers in [0, 79]")
    entry, path, expected_actor_hash = _verified_source(model)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["schema"], saved["kind"], saved["method_id"], saved["steps"], saved["next_episode"],
            saved["update_count"], saved["implementation_source_sha256"]) != (
        CHECKPOINT_SCHEMA, "final", "c_feature_credit_qmix", 40000, 80, 1249, implementation_fingerprints(),
    ):
        raise ValueError("LW checkpoint contract or completed budget differs")
    validate_checkpoint_contract(saved)
    config = source_config(saved)
    # source_config reconstructs the typed scientific settings without Git
    # provenance. The original run ID belongs to the archived snapshot.
    if (config.config_hash, config.seed, saved["config_snapshot"]["_metadata"]["run_id"],
            config.training.qmix.c_feature_backbone_mode) != (
        entry["config_hash"], 42, entry["run_id"], entry["backbone"],
    ):
        raise ValueError("LW serialized training identity differs")
    with torch.random.fork_rng(devices=[]):
        agent = build_qmix_agent(config).cpu().eval().requires_grad_(False)
    weights = {key.removeprefix("agent."): value for key, value in saved["online"].items() if key.startswith("agent.")}
    agent.load_state_dict(weights, strict=True)
    if state_digest(agent.state_dict()) != expected_actor_hash:
        raise ValueError("Frozen agent differs from the actor used for the LW paired evaluation")
    chunks = _selected_chunks(saved["replay"]["sequences"], episodes, agent.spec)
    identity = {key: entry[key] for key in ("model", "run_id", "config_hash", "checkpoint_sha256", "backbone")}
    identity.update(actor_sha256=expected_actor_hash, plan_sha256=PLAN_SHA256, checkpoint_path=str(path))
    return agent, config, chunks, identity
