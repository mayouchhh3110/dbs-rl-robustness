
import numpy as np
from copy import deepcopy
from stable_baselines3 import PPO
from environment.env import SpatialKuramoto
from environment.utils import generate_w0_with_locus
from environment.env_configs.env0 import params_dict_train

# Même environnement réduit que notre premier test
p = deepcopy(params_dict_train)
p["num_oscillators"] = 64
p["grid_size"] = [4, 4, 4]
p["locus_center"] = [2, 2, 2]
p["elec_coords"] = [[2, 2, 2]]
p["rec_coords"] = [[1, 1, 1]]
p["transient_state_len"] = 20.0
p["observe_wind_counts"] = 12
p["total_episode_len"] = 40
p["reward_func"] = "bbpow_action"
p["verbose"] = 0

np.random.seed(10)

w0, coords, grid, w0_base, locus, mask = generate_w0_with_locus(
    64, p["grid_size"], p["coord_modif"],
    p["locus_center"], p["locus_size"],
    p["wmuL"], p["wsdL"], show=False
)

p.update({
    "w0": w0,
    "w0_without_locus": w0_base,
    "locus_without_w0": locus,
    "locus_mask": mask,
    "neur_coords": coords,
    "neur_grid": grid
})

env = SpatialKuramoto(params_dict=p)

# Créer et entraîner l'agent PPO
model = PPO(
    "MlpPolicy",
    env,
    n_steps=128,
    batch_size=64,
    n_epochs=10,
    verbose=1,
    device="cpu",
    seed=10
)

print("Début de l'entraînement PPO...")
model.learn(total_timesteps=2048)

# Sauvegarder le modèle entraîné
model.save("ppo_test_2048_steps")

print("ENTRAÎNEMENT PPO TERMINÉ !")
env.close()


# ÉVALUATION : PPO vs aucune stimulation

import csv

def evaluate(name, use_ppo,seed):
    test_params = deepcopy(p)
    test_params["rand_seed"] = seed

    test_env = SpatialKuramoto(params_dict=test_params)
    obs, info = test_env.reset(seed=seed)

    rewards = []
    beta_powers = []
    stimulations = []

    done = False

    while not done:
        # Soit PPO choisit l'action, soit on ne stimule pas
        if use_ppo:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = np.array([0.0], dtype=np.float32)

        # Appliquer l'action au cerveau simulé
        obs, reward, terminated, truncated, info = test_env.step(action)

        # Enregistrer ce qui s'est passé
        rewards.append(float(reward))
        beta_powers.append(float(test_env.calculate_bbpow([obs[0]])))
        stimulations.append(abs(test_env.u[0]))

        done = terminated or truncated

    test_env.close()

    return {
        "seed": seed,
        "condition": name,
        "total_reward": sum(rewards),
        "mean_beta_power": np.mean(beta_powers),
        "mean_stimulation": np.mean(stimulations)
    }


results = []

for seed in [42, 43, 44]:
    results.append(evaluate("No stimulation", False, seed))
    results.append(evaluate("PPO", True, seed))

for result in results:
    print(result)

with open("pilot_comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("Résultats enregistrés dans pilot_comparison.csv !")
