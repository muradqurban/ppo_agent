import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import time
import os
from typing import Any, Dict, Tuple, Optional

from agent import ActorCriticAgent
from environment import TradingEnvironment

class PPOLogger:
    """A helper class for logging PPO training metrics to TensorBoard."""
    def __init__(self, log_dir: str, use_tensorboard: bool = True):
        self.use_tensorboard = use_tensorboard
        if self.use_tensorboard:
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard logging enabled. Log directory: {log_dir}")
        else:
            self.writer = None

    def log_scalar(self, tag: str, value: float, step: int):
        if self.writer:
            self.writer.add_scalar(tag, value, step)
    
    def log_episode_info(self, infos: Dict[str, Any], global_step: int):
        if "final_info" in infos:
            for info in infos.get("final_info", []):
                if info and "episode" in info:
                    ep_return = info['episode']['r']
                    ep_length = info['episode']['l']
                    print(f"Step={global_step}, Episodic Return={ep_return:.2f}, Length={ep_length}")
                    self.log_scalar("charts/episodic_return", ep_return, global_step)
                    self.log_scalar("charts/episodic_length", ep_length, global_step)

    def close(self):
        if self.writer:
            self.writer.close()

class PPO:
    """
    The main PPO learning algorithm class.

    Args:
        agent (ActorCriticAgent): The actor-critic agent to be trained.
        envs (gym.vector.VectorEnv): The vectorized environment for collecting experience.
        optimizer (optim.Optimizer): The optimizer for updating the agent's parameters.
        config (Dict[str, Any]): A dictionary containing all hyperparameters.
        device (torch.device): The device (CPU or CUDA) to run training on.
    """
    def __init__(self, agent: ActorCriticAgent, envs: Any, optimizer: optim.Optimizer, config: Dict[str, Any], device: torch.device):
        self.agent = agent
        self.envs = envs
        self.optimizer = optimizer
        self.config = config
        self.device = device

        self.logger = PPOLogger(config['log_dir'], config['use_tensorboard'])

        self.global_step = 0
        self.update_count = 0

    def learn(self, total_timesteps: int):
        """
        The main training loop.

        Args:
            total_timesteps (int): The total number of timesteps to train for.
        """
        num_updates = total_timesteps // self.config['batch_size']
        
        if self.config['anneal_lr']:
            lr_scheduler = lambda update: 1.0 - (update / num_updates)
            scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_scheduler)

        next_obs, _ = self.envs.reset()
        next_obs = torch.tensor(next_obs, device=self.device)
        next_done = torch.zeros(self.config['num_envs'], device=self.device)

        start_time = time.time()

        for update in range(1, num_updates + 1):
            self.update_count = update
            
            rollout_buffer, next_obs, next_done = self.collect_rollouts(next_obs, next_done)

            metrics = self.update_policy(rollout_buffer)
            
            sps = int((self.global_step) / (time.time() - start_time))
            print(f"Update {update}/{num_updates}, Global Step: {self.global_step}, SPS: {sps}")
            for key, value in metrics.items():
                self.logger.log_scalar(f"losses/{key}", value, self.global_step)
            self.logger.log_scalar("charts/learning_rate", self.optimizer.param_groups[0]["lr"], self.global_step)

            if self.config['anneal_lr']:
                scheduler.step()

        self.envs.close()
        self.logger.close()
        
        if self.config['save_model']:
            torch.save(self.agent.state_dict(), self.config['model_save_path'])
            print(f"Model saved to {self.config['model_save_path']}")
        
        return self.agent

    def collect_rollouts(self, next_obs: torch.Tensor, next_done: torch.Tensor) -> Tuple[Dict, torch.Tensor, torch.Tensor]:
        """
        Collects a batch of experience from the environments for `num_rollout_steps`.
        """
        buffer = {
            "obs": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']) + self.envs.single_observation_space.shape, device=self.device),
            "actions": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']) + self.envs.single_action_space.shape, device=self.device, dtype=torch.long),
            "log_probs": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']), device=self.device),
            "rewards": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']), device=self.device),
            "dones": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']), device=self.device),
            "values": torch.zeros((self.config['num_rollout_steps'], self.config['num_envs']), device=self.device),
        }

        self.agent.eval()
        with torch.no_grad():
            for step in range(self.config['num_rollout_steps']):
                self.global_step += self.config['num_envs']
                
                buffer["obs"][step] = next_obs
                buffer["dones"][step] = next_done

                action, log_prob, _, value = self.agent.get_action_and_value(next_obs)
                
                buffer["values"][step] = value.flatten()
                buffer["actions"][step] = action
                buffer["log_probs"][step] = log_prob

                next_obs, reward, terminated, truncated, infos = self.envs.step(action.cpu().numpy())
                done = terminated | truncated
                
                buffer["rewards"][step] = torch.tensor(reward, device=self.device).view(-1)
                next_obs = torch.tensor(next_obs, device=self.device)
                next_done = torch.tensor(done, device=self.device)
                
                self.logger.log_episode_info(infos, self.global_step)
            
            next_value = self.agent.estimate_value(next_obs).reshape(1, -1)
            advantages = self.compute_advantages(buffer["rewards"], buffer["values"], buffer["dones"], next_value, next_done)
            buffer["advantages"] = advantages
            buffer["returns"] = advantages + buffer["values"]

        return buffer, next_obs, next_done

    def compute_advantages(self, rewards, values, dones, next_value, next_done):
        """Computes Generalized Advantage Estimation (GAE)."""
        advantages = torch.zeros_like(rewards, device=self.device)
        last_gae_lambda = 0
        for t in reversed(range(self.config['num_rollout_steps'])):
            if t == self.config['num_rollout_steps'] - 1:
                next_non_terminal = 1.0 - next_done
                next_values = next_value
            else:
                next_non_terminal = 1.0 - dones[t + 1]
                next_values = values[t + 1]
            
            delta = rewards[t] + self.config['gamma'] * next_values * next_non_terminal - values[t]
            advantages[t] = last_gae_lambda = delta + self.config['gamma'] * self.config['gae_lambda'] * next_non_terminal * last_gae_lambda
        return advantages
        
    def update_policy(self, buffer: Dict) -> Dict:
        """Updates the policy and value networks using the collected rollout data."""
        b_obs = buffer["obs"].reshape((-1,) + self.envs.single_observation_space.shape)
        b_actions = buffer["actions"].reshape((-1,) + self.envs.single_action_space.shape)
        b_log_probs = buffer["log_probs"].reshape(-1)
        b_advantages = buffer["advantages"].reshape(-1)
        b_returns = buffer["returns"].reshape(-1)
        b_values = buffer["values"].reshape(-1)

        if self.config['normalize_advantages']:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        self.agent.train()
        for epoch in range(self.config['update_epochs']):
            batch_indices = np.random.permutation(self.config['batch_size'])
            
            for start in range(0, self.config['batch_size'], self.config['minibatch_size']):
                end = start + self.config['minibatch_size']
                mb_indices = batch_indices[start:end]

                _, new_log_prob, entropy, new_value = self.agent.get_action_and_value(
                    b_obs[mb_indices], b_actions[mb_indices]
                )

                log_ratio = new_log_prob - b_log_probs[mb_indices]
                ratio = torch.exp(log_ratio)

                pg_loss1 = -b_advantages[mb_indices] * ratio
                pg_loss2 = -b_advantages[mb_indices] * torch.clamp(ratio, 1 - self.config['surrogate_clip_threshold'], 1 + self.config['surrogate_clip_threshold'])
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                new_value = new_value.view(-1)
                if self.config['clip_value_function_loss']:
                    v_loss_unclipped = (new_value - b_returns[mb_indices]) ** 2
                    v_clipped = b_values[mb_indices] + torch.clamp(new_value - b_values[mb_indices], -self.config['surrogate_clip_threshold'], self.config['surrogate_clip_threshold'])
                    v_loss_clipped = (v_clipped - b_returns[mb_indices]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((new_value - b_returns[mb_indices]) ** 2).mean()

                entropy_loss = entropy.mean()

                loss = (pg_loss - self.config['entropy_loss_coefficient'] * entropy_loss + self.config['value_loss_coefficient'] * v_loss)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.config['max_grad_norm'])
                self.optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean().item()
            clip_frac = (torch.abs(ratio - 1.0) > self.config['surrogate_clip_threshold']).float().mean().item()
            explained_var = 1 - torch.var(b_returns - b_values) / torch.var(b_returns)
        
        return {
            "policy_loss": pg_loss.item(),
            "value_loss": v_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_frac,
            "explained_variance": explained_var.item()
        }