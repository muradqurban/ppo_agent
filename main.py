import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from typing import Dict, Any, List, Tuple

import config
from environment import TradingEnvironment
from agent import ActorCriticAgent
from ppo import PPO

def set_seed(seed: int):
    """Sets the seed for reproducibility across all relevant libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    print(f"Random seed set to {seed}")

class MultiEnvironment:
    """
    A wrapper for managing multiple parallel TradingEnvironment instances,
    especially for different symbols. This mimics a vectorized environment.
    """
    def __init__(self, data_configs: List[Dict[str, Any]], env_config: Dict[str, Any]):
        self.envs = [TradingEnvironment(
            {**env_config, **data_conf}
        ) for data_conf in data_configs]
        
        if not self.envs:
            raise ValueError("No environments were created. Check data configurations.")
        
        self.num_envs = len(self.envs)
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space

    def reset(self, seed: int = None) -> Tuple[np.ndarray, Dict]:
        """Resets all parallel environments."""
        obs_list = [env.reset(seed=seed + i if seed else None)[0] for i, env in enumerate(self.envs)]
        return np.stack(obs_list), {}

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """Steps all parallel environments with their respective actions."""
        results = [env.step(action) for env, action in zip(self.envs, actions)]
        
        next_obs = np.stack([res[0] for res in results])
        rewards = np.array([res[1] for res in results], dtype=np.float32)
        terminateds = np.array([res[2] for res in results], dtype=bool)
        truncateds = np.array([res[3] for res in results], dtype=bool)
        infos = [res[4] for res in results]
        
        return next_obs, rewards, terminateds, truncateds, infos

    def close(self):
        """Closes all environments."""
        for env in self.envs:
            env.close()

def load_data_and_features() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], List[str]]:
    """Loads all symbol data and feature configurations."""
    print("Loading data and feature configurations...")
    with open(config.FEATURE_CONFIG_JSON, 'r') as f:
        feature_config = json.load(f)['quantile_config']
        
    market_features = [f for f, _ in feature_config.get('categorical', {}).items() if not f.startswith("_")]
    market_features += feature_config.get('continuous', {}).get('features', [])
    
    data_dfs, market_features_dfs = {}, {}
    for symbol in config.SYMBOLS:
        file_path = os.path.join(config.DATA_DIR, symbol, f"{symbol}_1m_data.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            data_dfs[symbol] = df
            market_features_dfs[symbol] = df[market_features]
            print(f"  - Loaded data for {symbol.upper()} ({len(df)} rows)")
        else:
            print(f"  - WARNING: Data file not found for {symbol.upper()}. Skipping.")
    
    if not data_dfs:
        raise FileNotFoundError(f"No valid data files found in {config.DATA_DIR}. Aborting.")
        
    return data_dfs, market_features_dfs, market_features

def main():
    """The main function to set up and run the PPO training."""
    print("="*80)
    print(f"Starting PPO Training Run: {config.RUN_NAME}")
    print("="*80)

    set_seed(config.SEED)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dfs, market_features_dfs, market_features = load_data_and_features()

    print("\nCreating parallel environments...")
    data_configs = []
    for symbol in data_dfs.keys():
        for _ in range(config.ENVS_PER_SYMBOL):
            data_configs.append({
                "data_df": data_dfs[symbol],
                "market_features_df": market_features_dfs[symbol],
                "coin_name": symbol,
            })
    
    env_base_config = {
        'action_dim': config.ACTION_DIM,
        'trading_mode': config.TRADING_MODE,
        'data_back_window': config.DATA_BACK_WINDOW,
        'initial_balance': config.INITIAL_BALANCE,
        'max_drawdown_limit': config.MAX_DRAWDOWN_LIMIT,
        'stop_loss_atr_multiplier': config.STOP_LOSS_ATR_MULTIPLIER,
        'take_profit_multiplier': config.TAKE_PROFIT_MULTIPLIER,
        'min_stoploss_rate': config.MIN_STOPLOSS_RATE,
        'max_stoploss_rate': config.MAX_STOPLOSS_RATE,
        'time_bins': config.TIME_BINS,
        'price_diff_bins': config.PRICE_DIFF_BINS,
        'sl_distance_bins': config.SL_DISTANCE_BINS,
        'num_rollout_steps': config.NUM_ROLLOUT_STEPS,
    }
    
    envs = MultiEnvironment(data_configs, env_base_config)
    print(f"✓ Created {envs.num_envs} parallel environments.")

    print("\nInitializing Agent and Optimizer...")
    market_history_dim = config.DATA_BACK_WINDOW * len(market_features)
    
    position_features_config = {
        "pos_side": 3 if config.TRADING_MODE == 'dual' else 1,
        "price_diff_cat": len(config.PRICE_DIFF_BINS) + 1,
        "time_info_cat": len(config.TIME_BINS) + 1,
        "sl_distance_cat": len(config.SL_DISTANCE_BINS) + 1
    }
    
    agent_config = {
        "market_embedding_dim": config.MARKET_EMBEDDING_DIM,
        "position_embedding_dim": config.POSITION_EMBEDDING_DIM,
        "actor_critic_hidden_dim": config.ACTOR_CRITIC_HIDDEN_DIM,
    }

    agent = ActorCriticAgent(
        action_dim=envs.single_action_space.n,
        market_history_dim=market_history_dim,
        position_feature_cardinalities=position_features_config,
        config=agent_config
    ).to(device)
    
    optimizer = optim.Adam(agent.parameters(), lr=config.LEARNING_RATE, eps=1e-5)
    print(f"✓ Agent created with {sum(p.numel() for p in agent.parameters()):,} parameters.")

    ppo_config = {
        "num_envs": envs.num_envs,
        "batch_size": config.BATCH_SIZE,
        "minibatch_size": config.MINIBATCH_SIZE,
        "num_rollout_steps": config.NUM_ROLLOUT_STEPS,
        "update_epochs": config.UPDATE_EPOCHS,
        "gamma": config.GAMMA,
        "gae_lambda": config.GAE_LAMBDA,
        "normalize_advantages": config.NORMALIZE_ADVANTAGES,
        "surrogate_clip_threshold": config.SURROGATE_CLIP_THRESHOLD,
        "clip_value_function_loss": config.CLIP_VALUE_FUNCTION_LOSS,
        "entropy_loss_coefficient": config.ENTROPY_LOSS_COEFFICIENT,
        "value_loss_coefficient": config.VALUE_LOSS_COEFFICIENT,
        "max_grad_norm": config.MAX_GRAD_NORM,
        "target_kl": config.TARGET_KL,
        "anneal_lr": config.ANNEAL_LR,
        "use_tensorboard": config.USE_TENSORBOARD,
        "save_model": config.SAVE_MODEL,
        "log_dir": config.LOG_DIR,
        "model_save_path": config.MODEL_SAVE_PATH,
    }
    
    ppo = PPO(agent, envs, optimizer, ppo_config, device)
    print("✓ PPO algorithm initialized.")

    print("\n" + "="*80)
    print("Starting Training...")
    print("="*80)
    ppo.learn(total_timesteps=config.TOTAL_TIMESTEPS)

if __name__ == "__main__":
    main()