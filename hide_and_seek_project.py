import numpy as np
import torch
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from pettingzoo.mpe import simple_tag_v3
import gymnasium as gym
from gymnasium import spaces
import time


class Config:
    NUM_HIDERS = 2
    NUM_SEEKERS = 2
    NUM_OBSTACLES = 2
    MAX_CYCLES = 100
    TOTAL_TIMESTEPS = 2_000_000
    N_ENVS = 4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EVAL_EPISODES = 20


class HideSeekEnv(gym.Env):

    def __init__(self, agent_type="adversary"):
        super().__init__()
        self.agent_type = agent_type
        self.env = simple_tag_v3.parallel_env(
            num_good=Config.NUM_HIDERS,
            num_adversaries=Config.NUM_SEEKERS,
            num_obstacles=Config.NUM_OBSTACLES,
            max_cycles=Config.MAX_CYCLES,
            continuous_actions=False
        )

        self.controlled_agents = [a for a in self.env.possible_agents
                                  if agent_type in a]

        first_agent = self.controlled_agents[0]
        self.observation_space = self.env.observation_space(first_agent)
        self.action_space = self.env.action_space(first_agent)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        observations, infos = self.env.reset(seed=seed, options=options)
        obs = observations[self.controlled_agents[0]]
        return obs, {}

    def step(self, action):
        actions = {}
        for agent in self.env.agents:
            if agent in self.controlled_agents:
                actions[agent] = action
            else:
                actions[agent] = self.env.action_space(agent).sample()

        observations, rewards, terminations, truncations, infos = self.env.step(actions)

        if self.controlled_agents[0] in observations:
            obs = observations[self.controlled_agents[0]]
            reward = np.mean([rewards[a] for a in self.controlled_agents
                              if a in rewards])
            terminated = any([terminations[a] for a in self.controlled_agents
                              if a in terminations])
            truncated = any([truncations[a] for a in self.controlled_agents
                             if a in truncations])
        else:
            obs = np.zeros(self.observation_space.shape)
            reward = 0
            terminated = True
            truncated = False

        return obs, reward, terminated, truncated, {}

    def close(self):
        self.env.close()


def create_vectorized_env(agent_type, n_envs):
    def make_env():
        return HideSeekEnv(agent_type)

    return DummyVecEnv([make_env for _ in range(n_envs)])


def train_ppo(agent_type):
    print(f"\nTraining PPO for {agent_type}...")
    env = create_vectorized_env(agent_type, Config.N_ENVS)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        device=Config.DEVICE,
        verbose=0
    )

    start_time = time.time()
    model.learn(total_timesteps=Config.TOTAL_TIMESTEPS, progress_bar=False)
    training_time = time.time() - start_time

    env.close()

    print(f"Training completed in {training_time / 60:.1f} minutes")
    return model, training_time


def train_a2c(agent_type):
    print(f"\nTraining A2C for {agent_type}...")
    env = create_vectorized_env(agent_type, Config.N_ENVS)
    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=5,
        gamma=0.99,
        gae_lambda=0.95,
        device=Config.DEVICE,
        verbose=0
    )

    start_time = time.time()
    model.learn(total_timesteps=Config.TOTAL_TIMESTEPS, progress_bar=False)
    training_time = time.time() - start_time

    env.close()

    print(f"Training completed in {training_time / 60:.1f} minutes")
    return model, training_time


def evaluate_models(seeker_model, hider_model, num_episodes):
    print(f"\nEvaluating models over {num_episodes} episodes...")
    env = simple_tag_v3.parallel_env(
        num_good=Config.NUM_HIDERS,
        num_adversaries=Config.NUM_SEEKERS,
        num_obstacles=Config.NUM_OBSTACLES,
        max_cycles=Config.MAX_CYCLES,
        continuous_actions=False
    )

    seekers = [a for a in env.possible_agents if 'adversary' in a]
    hiders = [a for a in env.possible_agents if 'agent' in a]

    seeker_rewards = []
    hider_rewards = []

    for episode in range(num_episodes):
        observations, infos = env.reset()
        episode_seeker_reward = {agent: 0 for agent in seekers}
        episode_hider_reward = {agent: 0 for agent in hiders}

        while env.agents:
            actions = {}

            for agent in env.agents:
                obs = observations[agent]

                if agent in seekers:
                    action, _ = seeker_model.predict(obs, deterministic=True)
                    actions[agent] = action
                elif agent in hiders:
                    action, _ = hider_model.predict(obs, deterministic=True)
                    actions[agent] = action

            observations, rewards, terminations, truncations, infos = env.step(actions)

            for agent in seekers:
                if agent in rewards:
                    episode_seeker_reward[agent] += rewards[agent]

            for agent in hiders:
                if agent in rewards:
                    episode_hider_reward[agent] += rewards[agent]

        seeker_rewards.append(np.mean(list(episode_seeker_reward.values())))
        hider_rewards.append(np.mean(list(episode_hider_reward.values())))

    env.close()

    results = {
        'seeker_mean': np.mean(seeker_rewards),
        'seeker_std': np.std(seeker_rewards),
        'hider_mean': np.mean(hider_rewards),
        'hider_std': np.std(hider_rewards),
        'seeker_wins': sum(s > h for s, h in zip(seeker_rewards, hider_rewards))
    }

    return results


def main():
    print("=" * 70)
    print("Multi-Agent Reinforcement Learning: Hide and Seek")
    print("Algorithm Comparison: PPO vs A2C")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Device: {Config.DEVICE}")
    print(f"  Training steps: {Config.TOTAL_TIMESTEPS:,}")
    print(f"  Parallel environments: {Config.N_ENVS}")
    print(f"  Evaluation episodes: {Config.EVAL_EPISODES}")

    print("\n" + "=" * 70)
    print("Experiment 1: PPO Seekers vs A2C Hiders")
    print("=" * 70)

    ppo_seeker, ppo_seeker_time = train_ppo("adversary")
    a2c_hider, a2c_hider_time = train_a2c("agent")

    results_exp1 = evaluate_models(ppo_seeker, a2c_hider, Config.EVAL_EPISODES)

    print("\n" + "=" * 70)
    print("Experiment 2: A2C Seekers vs PPO Hiders")
    print("=" * 70)

    a2c_seeker, a2c_seeker_time = train_a2c("adversary")
    ppo_hider, ppo_hider_time = train_ppo("agent")

    results_exp2 = evaluate_models(a2c_seeker, ppo_hider, Config.EVAL_EPISODES)

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print("\nExperiment 1: PPO Seekers vs A2C Hiders")
    print("-" * 70)
    print(f"  PPO Seeker training time: {ppo_seeker_time / 60:.1f} minutes")
    print(f"  A2C Hider training time:  {a2c_hider_time / 60:.1f} minutes")
    print(f"  Seeker reward: {results_exp1['seeker_mean']:.2f} +/- {results_exp1['seeker_std']:.2f}")
    print(f"  Hider reward:  {results_exp1['hider_mean']:.2f} +/- {results_exp1['hider_std']:.2f}")
    print(f"  Seeker wins:   {results_exp1['seeker_wins']}/{Config.EVAL_EPISODES}")

    print("\nExperiment 2: A2C Seekers vs PPO Hiders")
    print("-" * 70)
    print(f"  A2C Seeker training time: {a2c_seeker_time / 60:.1f} minutes")
    print(f"  PPO Hider training time:  {ppo_hider_time / 60:.1f} minutes")
    print(f"  Seeker reward: {results_exp2['seeker_mean']:.2f} +/- {results_exp2['seeker_std']:.2f}")
    print(f"  Hider reward:  {results_exp2['hider_mean']:.2f} +/- {results_exp2['hider_std']:.2f}")
    print(f"  Seeker wins:   {results_exp2['seeker_wins']}/{Config.EVAL_EPISODES}")

    print("\n" + "=" * 70)
    print("ALGORITHM COMPARISON")
    print("=" * 70)

    print("\nPPO Performance:")
    print(f"  As Seeker: {results_exp1['seeker_mean']:.2f} reward")
    print(f"  As Hider:  {results_exp2['hider_mean']:.2f} reward")
    print(f"  Training time: {(ppo_seeker_time + ppo_hider_time) / 60:.1f} minutes")

    print("\nA2C Performance:")
    print(f"  As Seeker: {results_exp2['seeker_mean']:.2f} reward")
    print(f"  As Hider:  {results_exp1['hider_mean']:.2f} reward")
    print(f"  Training time: {(a2c_seeker_time + a2c_hider_time) / 60:.1f} minutes")

    print("\n" + "=" * 70)
    print("Comparison complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
