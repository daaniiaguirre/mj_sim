import argparse
import json
import os
import pickle
import subprocess
from collections import deque

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from PIL import Image
from tqdm.auto import tqdm

import wandb
from diffusion_policy.config_manager import get_config
from diffusion_policy.data import load_data
from diffusion_policy.model import dp_model
from diffusion_policy.process_dataset import (
    normalize_data,
    train_transform,
    unnormalize_data,
)

config = get_config()


class diffusion_agent:
    def __init__(self, model_name="model_final.ckpt"):
        self.device = torch.device(config["device_name"])
        print("[INFO] Using device:", self.device)

        self.model_name = model_name

        # Get diffusion policy model
        self.nets, self.ema = dp_model(self.device, config)

        # for this demo, we use DDPMScheduler with 100 diffusion iterations
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=config["num_diffusion_iters"],
            # the choise of beta schedule has big impact on performance
            # we found squared cosine works the best
            beta_schedule=config["beta_schedule"],
            # clip output to [-1,1] to improve stability
            clip_sample=True,
            # our network predicts noise (instead of denoised action)
            prediction_type="epsilon",
        )

        # Standard ADAM optimizer
        # Note that EMA parametesr are not optimized
        self.optimizer = torch.optim.AdamW(
            params=self.nets.parameters(),
            lr=config["lr"],
            weight_decay=config["weight_decay"],
        )

        # TODO: Probably easier to read if this is defined
        self.obs_horizon = config["obs_horizon"]
        self.num_epochs = config["num_epochs"]

        self.stats = None

        # To load the dictionary back from the file
        try:
            with open("stats.pkl", "rb") as f:
                self.stats = pickle.load(f)
            print(f"[INFO] stats loaded successfully \nstats {self.stats}")
        except Exception as E:
            print(f"[ERROR] {E}, stats not loaded!")

    def train(self):
        # Get the dataloader
        # self.dataloader, self.dataset = load_data(config)
        (
            self.train_dataloader,
            self.val_dataloader,
            self.train_dataset,
            self.val_dataset,
        ) = load_data(config)  # TODO: Move this to train function

        # Cosine LR schedule with linear warmup # TODO: Move this to train function
        self.lr_scheduler = get_scheduler(
            name="cosine",
            optimizer=self.optimizer,
            num_warmup_steps=config["num_warmup_steps"],
            # num_warmup_steps=int(0.1 * num_epochs * len(dataloader)),  # Reduced warmup steps
            num_training_steps=len(self.train_dataloader) * config["num_epochs"],
        )

        if config["wandb_name"] is not None:
            print("[INFO] Using WANDB")
            # Start a new run
            wandb.init(
                project=config["wandb_name"],  # Set your project name
                config=config,
            )

        lowest_val_loss = 999999
        loss_count = 0

        # Training loop!
        with tqdm(range(self.num_epochs), desc="Epoch") as tglobal:
            # epoch loop
            for epoch_idx in tglobal:
                epoch_loss = list()
                # batch loop
                with tqdm(self.train_dataloader, desc="Batch", leave=False) as tepoch:
                    for nbatch in tepoch:
                        nagent_pos = nbatch["agent_pos"][:, : self.obs_horizon].to(
                            self.device, dtype=torch.float
                        )
                        naction = nbatch["action"].to(self.device, dtype=torch.float)
                        B = nagent_pos.shape[0]
                        # if not config["GENERAL"]["run_with_only_states"]:
                        # data normalized in dataset
                        # device transfer
                        if not config["only_states"]:
                            nimage = nbatch["image"][:, : self.obs_horizon].to(
                                self.device, dtype=torch.float
                            )
                            nimage = nimage.to(torch.float32)  # Convert to FloatTensor

                            # encoder vision features
                            image_features = self.nets["vision_encoder"](
                                nimage.flatten(end_dim=1)
                            )
                            image_features = image_features.reshape(*nimage.shape[:2], -1)
                        # (B,obs_horizon,D)

                        # concatenate vision feature and low-dim obs

                        # concat with low-dim observations
                        
                    
                        if config["only_vision"]:
                            obs_features = torch.cat([image_features], dim=-1)
                        if config["only_states"]:
                             obs_features = torch.cat(
                                [nagent_pos], dim=-1
                            )
                        else:
                            obs_features = torch.cat(
                                [image_features, nagent_pos], dim=-1
                            )

                        

                        # else:
                        #     obs_features = torch.cat([nagent_pos], dim=-1)

                        obs_cond = obs_features.flatten(start_dim=1)
                        # (B, obs_horizon * obs_dim)

                        # sample noise to add to actions
                        noise = torch.randn(naction.shape, device=self.device)

                        # sample a diffusion iteration for each data point
                        timesteps = torch.randint(
                            0,
                            self.noise_scheduler.config.num_train_timesteps,
                            (B,),
                            device=self.device,
                        ).long()

                        # add noise to the clean images according to the noise magnitude at each diffusion iteration
                        # (this is the forward diffusion process)
                        noisy_actions = self.noise_scheduler.add_noise(
                            naction, noise, timesteps
                        )

                        # print("noisy_actions: ", noisy_actions.dtype)
                        # predict the noise residual
                        noise_pred = self.nets["noise_pred_net"](
                            noisy_actions, timesteps, global_cond=obs_cond
                        )

                        # L2 loss
                        loss = torch.nn.functional.mse_loss(noise_pred, noise)

                        # optimize
                        loss.backward()
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        # step lr scheduler every batch
                        # this is different from standard pytorch behavior
                        self.lr_scheduler.step()

                        # update Exponential Moving Average of the model weights
                        # FutureWarning: Passing a `torch.nn.Module` to `ExponentialMovingAverage.step` is deprecated. Please pass the parameters of the module instead.
                        self.ema.step(
                            self.nets
                        )  # NOTE: This is also different than theirs again because it doesn't work with our lib versions
                        # ema.step(nets.parameters())

                        # logging
                        loss_cpu = loss.item()
                        epoch_loss.append(loss_cpu)
                        tepoch.set_postfix(loss=loss_cpu)

                        # wandb.log({"loss": loss_cpu})

                # tglobal.set_postfix(loss=np.mean(epoch_loss))

                # if epoch_idx % config['eval_interval'] == 0:
                #     # frames = self.evaluate_model()
                #     #video_path = self.evaluate_model(seed=42, trials=2)
                #     torch.save(self.nets.state_dict(), os.path.join("models", self.model_name))
                #     # Run eval
                #     print("Running Evaluation script!")
                #     #process = subprocess.Popen(["python3", "run_model.py"])
                #     process = subprocess.Popen(["python3", "run_model.py", "--model_path", os.path.join("models", self.model_name)])

                #     process.wait()  # This blocks until the script completes

                # Compute average training loss
                mean_train_loss = np.mean(epoch_loss)
                tglobal.set_postfix(loss=mean_train_loss)

                # Validation phase
                self.nets.eval()
                val_loss = []
                with torch.no_grad():
                    for nbatch in self.val_dataloader:
                        nagent_pos = nbatch["agent_pos"][:, : self.obs_horizon].to(
                            self.device, dtype=torch.float
                        )
                        naction = nbatch["action"].to(self.device, dtype=torch.float)
                        B = nagent_pos.shape[0]

                        # Image processing
                        if not config["only_states"]:
                            nimage = nbatch["image"][:, : self.obs_horizon].to(
                                self.device, dtype=torch.float
                            )
                            nimage = nimage.to(torch.float32)

                            # Encoder vision features
                            image_features = self.nets["vision_encoder"](
                                nimage.flatten(end_dim=1)
                            )
                            image_features = image_features.reshape(*nimage.shape[:2], -1)

                        # Concatenate vision feature and low-dim obs

                        if config["only_vision"]:
                            obs_features = torch.cat([image_features], dim=-1)
                        if config["only_states"]:
                             obs_features = torch.cat(
                                [nagent_pos], dim=-1
                            )
                        else:
                            obs_features = torch.cat(
                                [image_features, nagent_pos], dim=-1
                            )


                        # if not config["only_vision"]:
                        #     obs_features = torch.cat(
                        #         [image_features, nagent_pos], dim=-1
                        #     )
                        # else:
                        #     obs_features = torch.cat([image_features], dim=-1)


                        obs_cond = obs_features.flatten(start_dim=1)

                        # Sample noise
                        noise = torch.randn(naction.shape, device=self.device)
                        timesteps = torch.randint(
                            0,
                            self.noise_scheduler.config.num_train_timesteps,
                            (B,),
                            device=self.device,
                        ).long()
                        noisy_actions = self.noise_scheduler.add_noise(
                            naction, noise, timesteps
                        )

                        # Predict noise residual
                        noise_pred = self.nets["noise_pred_net"](
                            noisy_actions, timesteps, global_cond=obs_cond
                        )

                        # Compute validation loss
                        loss = torch.nn.functional.mse_loss(noise_pred, noise)
                        val_loss.append(loss.item())

                mean_val_loss = np.mean(val_loss)

                loss_count += 1
                if lowest_val_loss > mean_val_loss:
                    lowest_val_loss = mean_val_loss
                    # Create the directory if it doesn't exist
                    os.makedirs(os.path.join("models", "best"), exist_ok=True)
                    torch.save(
                        self.nets.state_dict(),
                        os.path.join("models", "best", self.model_name),
                    )
                    print(
                        "Epochs: ", epoch_idx, " - lowest_val_loss: ", lowest_val_loss
                    )
                    loss_count = 0

                if loss_count >= config["early_stop"]:
                    print("Early stopping!")
                    break

                wandb.log(
                    {
                        "mean_epoch_loss": mean_train_loss,
                        "mean_val_loss": mean_val_loss,
                        #    "video": wandb.Video("output_video.mp4", fps=2, format="mp4")  # Log video
                    }
                )

                # Save a model every n'th epoch
                if epoch_idx % config["save_every_epoch"] == 0:
                    # torch.save(nets.state_dict(), f"model/model_{epoch_idx}.ckpt")
                    # torch.save(self.nets.state_dict(), config['save_ckpt_pth'])
                    torch.save(
                        self.nets.state_dict(), os.path.join("models", self.model_name)
                    )

        # Save model after training
        # torch.save(self.nets.state_dict(), config['save_ckpt_pth'])
        torch.save(self.nets.state_dict(), os.path.join("models", self.model_name))
        # Finish the run
        wandb.finish()

    def load_model(self, ckpt_path):
        # Load checkpoint
        state_dict = torch.load(ckpt_path, map_location=self.device)
        self.nets.load_state_dict(state_dict)
        # print(f"[INFO] Loaded weights: {ckpt_path}")

    def predict_action(self, obs_deque):
        # stack the last obs_horizon number of observations
        if not config["only_states"]:
            images = np.stack([x["image"] for x in obs_deque])
        print("agent_poses: ", [x["agent_pos"] for x in obs_deque])
        agent_poses = np.stack([x["agent_pos"] for x in obs_deque])

        # normalize observation
        nagent_poses = normalize_data(agent_poses, stats=self.stats["agent_pos"])
        # images are already normalized to [0,1]
        if not config["only_states"]:
            nimages = images
            # device transfer
            nimages = torch.from_numpy(nimages).to(self.device, dtype=torch.float32)
        nagent_poses = torch.from_numpy(nagent_poses).to(
            self.device, dtype=torch.float32
        )

        # infer action
        with torch.no_grad():
            B = 1
            # get image features
            if not config["only_states"]:
                image_features = self.nets["vision_encoder"](nimages)
                # (2,512)

                # concat with low-dim observations
                if not config["only_vision"]:
                    obs_features = torch.cat([image_features, nagent_poses], dim=-1)
                else:
                    obs_features = torch.cat([image_features], dim=-1)
            else:
                obs_features = torch.cat([nagent_poses], dim=-1)

            # reshape observation to (B,obs_horizon*obs_dim)
            obs_cond = obs_features.unsqueeze(0).flatten(start_dim=1)

            # initialize action from Guassian noise
            noisy_action = torch.randn(
                (B, config["pred_horizon"], config["action_dim"]), device=self.device
            )
            naction = noisy_action

            # init scheduler
            self.noise_scheduler.set_timesteps(config["num_diffusion_iters"])

            for k in self.noise_scheduler.timesteps:
                # predict noise
                noise_pred = self.nets["noise_pred_net"](
                    sample=naction, timestep=k, global_cond=obs_cond
                )

                # inverse diffusion step (remove noise)
                naction = self.noise_scheduler.step(
                    model_output=noise_pred, timestep=k, sample=naction
                ).prev_sample

        # unnormalize action
        naction = naction.detach().to("cpu").numpy()
        # (B, pred_horizon, action_dim)
        naction = naction[0]
        action_pred = unnormalize_data(naction, stats=self.stats["action"])

        # only take action_horizon number of actions
        start = self.obs_horizon - 1
        end = start + config["action_horizon"]
        action = action_pred[start:end, :]

        return action


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Argument parser for model path")
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the model file"
    )
    args = parser.parse_args()
    print(f"Model Path: {args.model_path}")

    # agent = diffusion_agent(model_name=f"model_final_ensemble_{i}.ckpt")
    agent = diffusion_agent(model_name=args.model_path)
    agent.train()

    # agent = diffusion_agent()
    # agent.load_model(ckpt_path='models/model_final.ckpt')
    # agent.train()

    # Train Ensemble models
    # for i in range(1,2):
    #    agent = diffusion_agent(model_name=f"model_final_ensemble_{i}.ckpt")
    #    agent.train()
