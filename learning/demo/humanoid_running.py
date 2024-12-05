import pickle

import jax
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from jax import numpy as jp

with open(
    "/home/vims/git/mj_sim/learning/data/humanoid/distinctive-universe-17/model.pickle",
    "rb",
) as f:
    params: tuple = pickle.load(f)

for k, v in params[1]["params"].items():
    print(k)
o_dim = len(params[1]["params"]["mean_std"]["bias"])
a_dim = len(params[1]["params"]["mean_std"]["bias"])
o_dim = 336
a_dim = 84

network_factory = ppo_networks.make_ppo_networks
if True:
    normalize = running_statistics.normalize
ppo_network = network_factory(o_dim, a_dim, preprocess_observations_fn=normalize)
make_policy = ppo_networks.make_inference_fn(ppo_network)

jit_policy = jax.jit(make_policy(params, deterministic=True))

print(jit_policy)

rng = jax.random.PRNGKey(0)
o = jp.zeros(336)
act_rng, rng = jax.random.split(rng)

ctrl, _ = jit_policy(o, act_rng)

print("my_ctrl = ", ctrl)

# # save inference function
# with open(session_path / "inference_fn.pickle", "wb") as f:
#     pickle.dump(make_inference_fn, f)


# print(params[1])
# print(params[1]["params"]["bias"])


# _ROOT = Path(__file__).parent.parent
# _DATA = _ROOT / "learning" / "data"
# _SESSION = _DATA / env_name / session_name

# with open(_SESSION / )


# jit_inference_fn = jax.jit(make_inference_fn(params, deterministic=True))
# rng = jax.random.PRNGKey(0)
# act_rng, rng = jax.random.split(rng)
# jit_reset = jax.jit(env.reset)
# jit_step = jax.jit(env.step)
# state = jit_reset(rng)

# ctrl, _ = jit_inference_fn(state.obs, act_rng)
