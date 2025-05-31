import torch
from diffusers.training_utils import EMAModel

from diffusion_policy.diffusion_network import ConditionalUnet1D
from diffusion_policy.vision import get_vision_encoder


def dp_model(device, config):
    # Init the vision encoder
    # vision_encoder = get_vision_encoder(name=config['RESNET'], weights=config['WEIGHTS'])
    # vision_encoder = get_vision_encoder(name="resnet18", weights=None)
    # vision_encoder = get_vision_encoder(name="resnet50", weights="IMAGENET1K_V1")
    vision_encoder = get_vision_encoder(
        name=config["vision_model"], weights=config["vision_weights"]
    )

    # vision_encoder = get_vision_encoder(name="resnet50", weights=None)

    # create network object
    if config["only_states"]:
        noise_pred_net = ConditionalUnet1D(
            input_dim=config["action_dim"],
            global_cond_dim=(config["obs_dim"])
            * config["obs_horizon"],
        )
    else:
        noise_pred_net = ConditionalUnet1D(
            input_dim=config["action_dim"],
            global_cond_dim=(config["obs_dim"] + config["vision_feature_dim"])
            * config["obs_horizon"],
        )

    # the final arch has 2 parts
    if config["only_states"]:
        nets = torch.nn.ModuleDict(
            {"noise_pred_net": noise_pred_net}
        )
    else:
        nets = torch.nn.ModuleDict(
            {"vision_encoder": vision_encoder, "noise_pred_net": noise_pred_net}
        )

    # # device transfer
    # device = torch.device("cuda") # Run with "cuda" or "cpu"
    _ = nets.to(device)

    # Load checkpoint
    ckpt_path = config["ckpt_path"]
    if ckpt_path != "":
        try:
            state_dict = torch.load(ckpt_path, map_location=config["device_name"])
            nets.load_state_dict(state_dict)
            print(f"[INFO] Loaded weights: {ckpt_path}")
        except Exception as E:
            print(f"[Error] {E} SKIPPING CHECKPOINT!")

    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    # NOTE: This is different in their example, but theirs don't work with our lib-versions
    ema = EMAModel(model=nets, power=0.75, parameters=nets.parameters())

    return nets, ema
