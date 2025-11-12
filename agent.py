from typing import Any, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    """
    Initializes the weights of a linear layer using orthogonal initialization,
    which is a common practice in reinforcement learning for stable training.

    Args:
        layer (nn.Module): The linear layer to initialize.
        std (float): The standard deviation for the orthogonal initialization.
        bias_const (float): The constant value to initialize the bias with.

    Returns:
        nn.Module: The initialized layer.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCriticAgent(nn.Module):
    """
    A discrete Actor-Critic agent for the PPO algorithm.
    This agent processes both continuous market history and categorical position
    states to produce actions and state-value estimates.
    """
    def __init__(self,
                 action_dim: int,
                 market_history_dim: int,
                 position_feature_cardinalities: Dict[str, int],
                 config: Dict[str, Any]
                 ):
        super().__init__()
        self.config = config
        self.market_history_dim = market_history_dim
        
        self.market_processor = nn.Sequential(
            layer_init(nn.Linear(market_history_dim, config['market_embedding_dim'])),
            nn.ReLU()
        )
        
        self.position_feature_order = list(position_feature_cardinalities.keys())
        self.position_embeddings = nn.ModuleDict()
        for name, num_categories in position_feature_cardinalities.items():
            self.position_embeddings[name] = nn.Embedding(
                num_categories,
                config['position_embedding_dim']
            )
        
        total_position_embedding_dim = config['position_embedding_dim'] * len(self.position_feature_order)
        
        total_input_dim = config['market_embedding_dim'] + total_position_embedding_dim

        self.actor_net = nn.Sequential(
            layer_init(nn.Linear(total_input_dim, config['actor_critic_hidden_dim'])),
            nn.ReLU(),
            layer_init(nn.Linear(config['actor_critic_hidden_dim'], config['actor_critic_hidden_dim'])),
            nn.ReLU(),
            layer_init(nn.Linear(config['actor_critic_hidden_dim'], action_dim), std=0.01)
        )

        self.critic_net = nn.Sequential(
            layer_init(nn.Linear(total_input_dim, config['actor_critic_hidden_dim'])),
            nn.ReLU(),
            layer_init(nn.Linear(config['actor_critic_hidden_dim'], config['actor_critic_hidden_dim'])),
            nn.ReLU(),
            layer_init(nn.Linear(config['actor_critic_hidden_dim'], 1), std=1.0)
        )

    def _process_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """
        Internal method to process the raw observation tensor into a combined
        feature vector for the actor and critic networks.

        Args:
            observation (torch.Tensor): The raw observation from the environment.

        Returns:
            torch.Tensor: The processed feature vector.
        """
        market_history_part = observation[..., :self.market_history_dim]
        position_state_part = observation[..., self.market_history_dim:]

        market_embed = self.market_processor(market_history_part.float())
        
        pos_embeds = [
            self.position_embeddings[name](position_state_part[..., i].long()) 
            for i, name in enumerate(self.position_feature_order)
        ]
        position_embed_cat = torch.cat(pos_embeds, dim=-1)
        
        combined_features = torch.cat([market_embed, position_embed_cat], dim=-1)
        
        return combined_features

    def get_action_distribution(self, observation: torch.Tensor) -> Categorical:
        """
        Computes the action distribution for a given observation.

        Args:
            observation (torch.Tensor): The environment observation.

        Returns:
            Categorical: A PyTorch distribution object representing the policy.
        """
        features = self._process_observation(observation)
        logits = self.actor_net(features)
        return Categorical(logits=logits)

    def estimate_value(self, observation: torch.Tensor) -> torch.Tensor:
        """
        Estimates the value of a given state (observation).

        Args:
            observation (torch.Tensor): The environment observation.

        Returns:
            torch.Tensor: A tensor containing the single value estimate.
        """
        features = self._process_observation(observation)
        return self.critic_net(features)

    def get_action_and_value(self, observation: torch.Tensor, action: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        A comprehensive forward pass that returns action, log probability, entropy, and value.
        If an action is provided, it calculates the log_prob and entropy for that specific action.
        If no action is provided, it samples a new action from the policy.

        Args:
            observation (torch.Tensor): The environment observation.
            action (torch.Tensor, optional): A specific action to evaluate. Defaults to None.

        Returns:
            A tuple containing:
            - The action (sampled or provided).
            - The log probability of the action.
            - The entropy of the policy distribution.
            - The estimated value of the state.
        """
        action_dist = self.get_action_distribution(observation)
        
        if action is None:
            action = action_dist.sample()
            
        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()
        value = self.estimate_value(observation)
        
        return action, log_prob, entropy, value