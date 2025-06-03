import json

from torchvision import transforms

# transforms
train_transform = transforms.Compose(
    [
        transforms.CenterCrop((480, 480)),
        # transforms.CenterCrop((1080, 1080)),
        # transforms.CenterCrop((300, 300)),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),  # Converts the image to a tensor and normalizes it to [0, 1]
        # ImageNet normalize
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# config = {
#     "wandb_name": "TMRB_UQ_INSERTION_TEST",  # WANDB project name. if None, then it won't use wandb
#     "device_name": "cuda",
#     "dataset_path": "data",
#     "save_every_epoch": 10,
#     "save_ckpt_pth": "models/model_final.ckpt",
#     "ckpt_path": "",
#     "lr": 1.0e-04,
#     "batch_size": 8,
#     "num_epochs": 10000,
#     "num_diffusion_iters": 100,
#     "beta_schedule": "squaredcos_cap_v2",  # "linear", "scaled_linear", or "squaredcos_cap_v2"
#     "weight_decay": 0.001, #0.05,
#     "num_warmup_steps": 100,
#     "obs_horizon": 4,
#     "pred_horizon": 8,
#     "action_horizon": 4,
#     "action_dim": 10,
#     "obs_dim": 10,
#     "vision_feature_dim": 512,  # 2048 -> resnet50,
#     "only_vision": 0,  # Remember to set obs_dim to zero
#     "vision_model": "resnet18",
#     "vision_weights": "IMAGENET1K_V1",  # None for random weights- # IMAGENET1K_V1
#     "eval_interval": 100,
#     "early_stop": 250,
# }


def get_config():
    f = open("diffusion_policy/config.json")
    config = json.load(f)
    return config
