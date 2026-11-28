"""Run the registered single-slot memory interventions on archived LW inputs."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from src.env import U2UMECEnvironment
from src.models.qmix_replay import QMIXLearner

from .lw_memory_probe_inputs import load_inputs
from .lw_memory_probe_scoring import measure_episode
from .lw_memory_probe_summary import summarize_condition, summarize_episode


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "logs/config_lw_memory_probe_20261124.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weight_digest(agent):
    audit = hashlib.sha256()
    for name, tensor in sorted(agent.state_dict().items()):
        audit.update(name.encode())
        audit.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return audit.hexdigest()


def forbid(*args, **kwargs):
    raise RuntimeError("This offline diagnostic cannot advance the environment or learner")


def evaluation_guards(stack):
    stack.enter_context(torch.inference_mode())
    for owner, operation in (
        (U2UMECEnvironment, "reset"),
        (U2UMECEnvironment, "step"),
        (QMIXLearner, "update"),
        (torch.optim.Adam, "step"),
    ):
        stack.enter_context(patch.object(owner, operation, forbid))


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    output = {key: ROOT / value for key, value in protocol["outputs"].items()}
    if any(path.parent != ROOT / "logs" or path.exists() for path in output.values()):
        raise FileExistsError("Expected unused registered output paths directly in logs/")
    episodes = protocol["episode_ids"]
    models = protocol["models"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    identity = {}
    pools = {}
    actors = {}
    configs = {}
    for model in models:
        print(f"Verifying and reading {model}", flush=True)
        agent, config, chunks, receipt = load_inputs(model, episodes)
        if sorted(chunks) != sorted(episodes):
            raise ValueError(f"Incomplete selected episodes for {model}")
        actors[model] = agent.eval()
        configs[model] = config
        pools[model] = chunks
        identity[model] = receipt

    original_weights = {model: weight_digest(agent) for model, agent in actors.items()}
    source_files = sorted(Path(__file__).parent.glob("lw_memory_probe*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in [PROTOCOL, *source_files]}
    results = []
    # The first episode is fully scored before opening the append-only ledger.
    # A failed preflight thus produces no file that could be mistaken for evidence.
    with ExitStack() as stack:
        evaluation_guards(stack)
        ledger = None
        for source in protocol["replay_sources"]:
            for model in models:
                episode_summaries = []
                for episode in episodes:
                    chunks = pools[source][episode]
                    observations = measure_episode(actors[model], chunks, configs[model])
                    snapshot = summarize_episode(observations, chunks, configs[model])
                    entry = {"model": model, "replay_source": source,
                             "episode": episode, "summary": snapshot}
                    line = json.dumps(entry, allow_nan=False)
                    if ledger is None:
                        ledger = stack.enter_context(output["episodes"].open("x", encoding="utf-8"))
                    ledger.write(line + "\n")
                    ledger.flush()
                    episode_summaries.append(snapshot)
                    print(f"{model} on {source}, episode {episode} verified "
                          f"({len(observations)} eligible branch decisions)", flush=True)
                results.append({"model": model, "replay_source": source,
                                "summary": summarize_condition(episode_summaries)})
    if original_weights != {model: weight_digest(agent) for model, agent in actors.items()}:
        raise ValueError("Model weights changed during the offline probe")
    if any(digest(ROOT / name) != expected for name, expected in hashes.items()):
        raise ValueError("Diagnostic source or protocol changed during execution")
    receipt = {
        "status": "PASS", "batch": protocol["batch"], "identities": identity,
        "protocol_and_source_sha256": hashes, "online_agent_sha256_before_and_after": original_weights,
        "episode_ledger_sha256": digest(output["episodes"]), "conditions": results,
        "model_donor_episode_count": len(episodes) * len(results),
        "offline_only": True, "new_environment_steps": 0, "optimizer_updates": 0,
    }
    encoded = json.dumps(receipt, indent=2, allow_nan=False)
    with output["summary"].open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(f"PASS {output['summary']}", flush=True)


if __name__ == "__main__":
    main()
