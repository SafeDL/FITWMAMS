"""Pinned Flow Planner's pure learned inference interface for Gate A."""

from dataclasses import replace
import hashlib
import sys

import numpy as np
import torch

from tools.artifact_paths import PROJECT_ROOT
from tools.upstream_source import verify_upstream_checkout

WORKSPACE = PROJECT_ROOT / "external_resources/nuplan_workspace"
SOURCE = PROJECT_ROOT / "external_resources/upstream_code/flow_planner"
ASSETS = PROJECT_ROOT / "ads/flow_planner/artifacts"
COMMIT = "366df7654d7b7fa77f9d2577279da63127c6d2f8"
MODEL_REVISION = "b627934a8db3021892afd13f5278ba0149532efc"
SHA256 = "9231b4c02968c9e42dd2881ad3e7dd4bd362796f7b2c0158e0458c4ab3bde88e"
MODEL = PROJECT_ROOT / "ads/flow_planner/artifacts/model.pth"
CONFIG = ASSETS / "model_config.yaml"
DATASET_CONFIG = SOURCE / "flow_planner/script/data/dataset/nuplan_data.yaml"

FIELD_NAMES = {"ego_past": "ego_agent_past", "ego_current": "ego_current_state", "neighbor_past": "neighbor_agents_past",
               "lanes": "lanes", "lanes_speedlimit": "lanes_speed_limit", "lanes_has_speedlimit": "lanes_has_speed_limit",
               "routes": "route_lanes", "routes_speedlimit": "route_lanes_speed_limit",
               "routes_has_speedlimit": "route_lanes_has_speed_limit", "map_objects": "static_objects"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sources():
    commit = verify_upstream_checkout("Flow-Planner", COMMIT)
    if file_hash(MODEL) != SHA256:
        raise ValueError("Official Flow Planner release identity differs")
    return {"source": "https://github.com/DiffusionAD/Flow-Planner", "source_commit": commit,
            "source_license": "MIT", "source_license_sha256": file_hash(SOURCE / "LICENSE"),
            "weights_url": f"https://huggingface.co/ttwhy/flow-planner/resolve/{MODEL_REVISION}/model.pth",
            "weights_sha256": SHA256, "config_sha256": file_hash(CONFIG), "weights_license": "MIT",
            "dataset_defaults_sha256": file_hash(DATASET_CONFIG)}


def load_network(device, checkpoint=None):
    verify_sources()
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config = OmegaConf.load(CONFIG)
    config.device = str(device)
    config.model.device = str(device)
    if "data" not in config:
        dataset = OmegaConf.load(DATASET_CONFIG)
        config.data = {"dataset": {"train": {"future_downsampling_method": dataset.train.future_downsampling_method,
                                               "predicted_neighbor_num": config.model.neighbor_pred_num}}}
    network = instantiate(config.model).to(device)
    release = torch.load(MODEL if checkpoint is None else checkpoint, weights_only=True, map_location="cpu")
    weights = release.get("ema_state_dict", release.get("state_dict", release))
    network.load_state_dict({key.removeprefix("module."): tensor for key, tensor in weights.items()}, strict=True)
    return network.eval()


class FlowPlannerCandidate:
    algorithm = "flow_planner"

    def __init__(self, device):
        self.device = torch.device(device)
        self.network = load_network(self.device)

    def inputs(self, features):
        from flow_planner.data.dataset.nuplan import NuPlanDataSample

        features = [self.ego_channels(sample) for sample in features]
        tensors = {field: torch.as_tensor(np.stack([sample[key] for sample in features]), device=self.device)
                   for field, key in FIELD_NAMES.items()}
        return NuPlanDataSample(batched=True, **tensors)

    def ego_channels(self, sample):
        """Expand the legacy Diffusion Planner schema to the official Flow shapes."""
        result = dict(sample)
        current = result["ego_current_state"]
        if current.shape == (10,):
            length, width = result.get("ego_dimensions", (5.176, 2.297))
            attributes = np.array([width, length, 1., 0., 0., 0.], np.float32)
            result["ego_current_state"] = np.concatenate((current, attributes))
            past = result.get("ego_agent_past")
            if past is None:
                if self.network.model_encoder.with_ego_history:
                    raise ValueError("The selected model requires ego pose history")
                result["ego_agent_past"] = np.zeros((21, 14), np.float32)
            else:
                sizes = np.broadcast_to(attributes, (len(past), len(attributes))) * np.any(past != 0., axis=1, keepdims=True)
                result["ego_agent_past"] = np.concatenate((past[:, :8], sizes), axis=1)
        return result

    def native_sample(self, samples, contexts, *, track_grad=False):
        """Use the official inference steps with independent, explicit initial noise per case."""
        from flow_matching.solver.ode_solver import ODESolver
        from flow_planner.model.flow_planner_model.flow_utils.velocity_model import VelocityModel
        from flow_planner.model.model_utils.traj_tool import assemble_actions

        self.network.eval()
        values = self.inputs([sample["features"] for sample in samples])
        network = self.network
        params = network.planner_params
        flags = torch.ones(len(samples), dtype=torch.int32, device=self.device)
        inputs, _ = network.prepare_model_input(flags, values, use_cfg=False, is_training=False)
        encoded = network.encoder(**network.extract_encoder_inputs(inputs))
        extra = network.extract_decoder_inputs(encoded, inputs)
        seeds, shape = [], (network.action_num, params["action_len"], params["state_dim"])
        for context, decision in contexts:
            stream = replace(context, algorithm=self.algorithm)
            generator = torch.Generator(device="cpu").manual_seed(stream.seed_for(decision, "flow_planner_native_inference"))
            seeds.append(torch.randn(shape, generator=generator))
        ode = network.flow_ode
        reference = torch.stack(seeds).to(self.device) * ode.sample_params["sample_temperature"]
        velocity = VelocityModel(network.decoder, ode.path, ode.translation_funcs[(network.model_type, "velocity")],
                                 use_cfg=False, cfg_weight=1.)
        sampled = ODESolver(velocity_model=velocity).sample(x_init=reference, step_size=1. / ode.sample_params["sample_steps"],
                  method=ode.sample_params["sample_method"], enable_grad=track_grad, **extra)
        result = assemble_actions(sampled, params["future_len"], params["action_len"], params["action_overlap"],
                                  params["state_dim"], network.assemble_method)
        return network.data_processor.state_postprocess(result)[:, 0]
