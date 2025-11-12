import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple
from portfolio_manager import PortfolioManager, InvalidActionError

class TradingEnvironment(gym.Env):
    """
    A financial trading environment for reinforcement learning, compliant with
    the Gymnasium API.

    This environment simulates trading a single asset. It uses a PortfolioManager
    to handle the mechanics of trading, while this class manages the agent-
    environment interaction loop.

    Args:
        env_config (Dict[str, Any]): A dictionary containing all necessary
                                     configurations for the environment.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        self.config = env_config
        self.pm = PortfolioManager(self.config)

        self.action_space = spaces.Discrete(self.config['action_dim'])

        num_market_features = self.config['market_features_df'].shape[1]
        market_history_size = self.config['data_back_window'] * num_market_features
        position_state_size = 4 
        total_obs_size = market_history_size + position_state_size
        
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(total_obs_size,),
            dtype=np.int32
        )

        self.df = self.config['data_df']
        self.market_features = self.config['market_features_df'].values
        self.max_steps = len(self.df)

        self.start_step_range = (
            self.config['data_back_window'],
            self.max_steps - self.config.get('num_rollout_steps', 2048) - 2
        )
        self.current_step = 0

    def reset(self, *, seed: int = None, options: Dict[str, Any] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Resets the environment to a new random starting point.

        Returns:
            A tuple containing the initial observation and an info dictionary.
        """
        super().reset(seed=seed)
        self.pm.reset()
        
        self.current_step = self.np_random.integers(
            self.start_step_range[0], self.start_step_range[1]
        )
        
        return self._create_observation(), self._get_info()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one time step within the environment.

        Args:
            action (int): The action taken by the agent.

        Returns:
            A tuple containing the next observation, reward, terminated flag,
            truncated flag, and an info dictionary.
        """
        logical_action = self._map_action(action)
        pos_opened, pos_closed = self._execute_trade_action(logical_action)

        self.current_step += 1
        current_data = self.df.iloc[self.current_step]
        
        stopped, targeted = self.pm.check_sl_tp(self.current_step, current_data['high'], current_data['low'])
        if stopped or targeted: pos_closed = True

        self.pm.update_net_worth(current_data['close'])
        reward = self._calculate_reward(pos_opened, pos_closed, stopped, targeted)

        terminated = self.current_step >= self.max_steps - 2
        truncated = self.pm.net_worth < self.config['initial_balance'] * (1.0 - self.config['max_drawdown_limit'])
        if truncated:
            reward = -1.0
        
        return self._create_observation(), reward, terminated, truncated, self._get_info()

    def _create_observation(self) -> np.ndarray:
        """Constructs the observation vector for the agent."""
        start_idx = self.current_step - self.config['data_back_window']
        end_idx = self.current_step
        market_history = self.market_features[start_idx:end_idx].flatten()

        current_price = self.df['close'].iloc[self.current_step]
        position_state = self.pm.create_position_state(self.current_step, current_price)

        observation = np.concatenate((market_history, position_state)).astype(np.int32)
        
        assert observation.shape[0] == self.observation_space.shape[0], \
            f"Observation shape mismatch: expected {self.observation_space.shape[0]}, got {observation.shape[0]}"
            
        return observation

    def _calculate_reward(self, pos_opened: bool, pos_closed: bool, stopped: bool, targeted: bool) -> float:
        """
        Calculates the reward for the current step.
        The reward function is crucial for guiding the agent's learning.
        """
        reward = np.log(self.pm.net_worth / self.pm.prev_net_worth) if self.pm.prev_net_worth > 0 else 0.0

        if pos_closed:
            if targeted: reward += 0.05
            elif stopped: reward -= 0.05
        
        if self.pm.position['side'] != 0:
            reward -= 0.0001
            
        return float(np.clip(reward * 10, -1.0, 1.0))

    def _get_info(self) -> Dict[str, Any]:
        """Returns a dictionary with diagnostic information for logging."""
        win_rate = self.pm.win_trades / self.pm.total_trades if self.pm.total_trades > 0 else 0
        return {
            "net_worth": self.pm.net_worth,
            "max_drawdown": self.pm.max_drawdown,
            "total_trades": self.pm.total_trades,
            "win_rate": win_rate,
            "episode": {
                "r": self.pm.net_worth - self.config['initial_balance'],
                "l": self.current_step,
            }
        }

    def _map_action(self, action: int) -> str:
        """Maps an integer action from the agent to a logical string action."""
        mode_map = {
            'long_only': {0: 'HOLD', 1: 'OPEN_LONG', 2: 'CLOSE'},
            'short_only': {0: 'HOLD', 1: 'OPEN_SHORT', 2: 'CLOSE'},
            'dual': {0: 'HOLD', 1: 'OPEN_LONG', 2: 'OPEN_SHORT', 3: 'CLOSE'}
        }
        return mode_map[self.config['trading_mode']].get(action, 'HOLD')

    def _execute_trade_action(self, logical_action: str) -> Tuple[bool, bool]:
        """
        Translates the logical action into a call to the PortfolioManager.

        Returns:
            A tuple (position_opened, position_closed) for reward calculation.
        """
        pos_opened, pos_closed = False, False
        current_data = self.df.iloc[self.current_step]

        try:
            if logical_action == 'OPEN_LONG' and self.pm.position['side'] != 1:
                if self.pm.position['side'] == -1:
                    self.pm.close_position(self.current_step, current_data['close'])
                    pos_closed = True
                self.pm.open_position(1, self.current_step, current_data['close'], current_data['atr_14'])
                pos_opened = True

            elif logical_action == 'OPEN_SHORT' and self.pm.position['side'] != -1:
                if self.pm.position['side'] == 1:
                    self.pm.close_position(self.current_step, current_data['close'])
                    pos_closed = True
                self.pm.open_position(-1, self.current_step, current_data['close'], current_data['atr_14'])
                pos_opened = True

            elif logical_action == 'CLOSE' and self.pm.position['side'] != 0:
                self.pm.close_position(self.current_step, current_data['close'])
                pos_closed = True
        except InvalidActionError:
            pass
        return pos_opened, pos_closed