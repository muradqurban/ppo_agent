import numpy as np
from typing import Dict, Any, Tuple

class InvalidActionError(Exception):
    pass

class PortfolioManager:
    """
    Manages the state and logic of the trading portfolio.

    This class is responsible for:
    - Tracking balance, net worth, and performance metrics.
    - Executing trade actions: opening, closing, and modifying positions.
    - Calculating profit and loss (PnL), commissions, and unrealized gains.
    - Implementing risk management rules like stop-loss and take-profit.
    - Maintaining a history of all completed trades.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.initial_balance = config['initial_balance']
        self.reset()

    def reset(self):
        """Resets all portfolio and position states to their initial values."""
        self.balance = self.initial_balance
        self.net_worth = self.initial_balance
        self.prev_net_worth = self.initial_balance
        self.peak_net_worth = self.initial_balance
        self.max_drawdown = 0.0
        self.position = self._create_empty_position()
        self.trade_history = []
        
        self.total_trades = 0
        self.win_trades = 0
        self.loss_trades = 0
        self.total_commission = 0.0
        self.total_pnl = 0.0
        self.total_sl_exits = 0
        self.total_tp_exits = 0

    def _create_empty_position(self) -> Dict[str, Any]:
        """Returns a dictionary representing a clean, empty position."""
        return {
            'side': 0,
            'size': 0.0,
            'value': 0.0,
            'entry_price': 0.0,
            'entry_step': 0,
            'stop_price': 0.0,
            'target_price': 0.0,
            'stop_rate': 0.0,
            'commission': 0.0,
        }

    def _calculate_pnl(self, size: float, exit_price: float) -> float:
        """Calculates the gross profit or loss for a trade."""
        if self.position['side'] == 1:
            return size * (exit_price - self.position['entry_price'])
        elif self.position['side'] == -1:
            return size * (self.position['entry_price'] - exit_price)
        return 0.0

    def _process_transaction(self, amount: float, price: float) -> Tuple[float, float, float]:
        """Calculates commission and the resulting size from a given cash amount."""
        commission = amount * self.config.get('transaction_rate', 0.00065)
        investable_amount = amount - commission
        size = investable_amount / price
        return size, investable_amount, commission

    def open_position(self, side: int, current_step: int, price: float, atr: float):
        """
        Opens a new long (1) or short (-1) position using the full available balance.

        Args:
            side (int): The direction of the trade (1 for long, -1 for short).
            current_step (int): The current timestep in the environment.
            price (float): The current price of the asset.
            atr (float): The current Average True Range (ATR) for dynamic SL/TP calculation.
        """
        if self.position['side'] != 0:
            raise InvalidActionError("Cannot open a new position while one is already active.")
        if self.balance <= 0: return

        atr_ratio = atr / price if price > 0 else 0
        stop_rate_raw = atr_ratio * self.config['stop_loss_atr_multiplier']
        stop_rate = np.clip(stop_rate_raw, self.config['min_stoploss_rate'], self.config['max_stoploss_rate'])
        tp_rate = stop_rate * self.config['take_profit_multiplier']

        amount_to_invest = self.balance
        size, investable_value, commission = self._process_transaction(amount_to_invest, price)

        self.balance -= amount_to_invest
        self.position = {
            'side': side,
            'size': size,
            'value': investable_value,
            'entry_price': price,
            'entry_step': current_step,
            'stop_price': price * (1 - stop_rate * side),
            'target_price': price * (1 + tp_rate * side),
            'stop_rate': stop_rate,
            'commission': commission,
        }

    def close_position(self, current_step: int, exit_price: float):
        """
        Closes the currently active position.

        Args:
            current_step (int): The current timestep in the environment.
            exit_price (float): The price at which the position is closed.
        """
        if self.position['side'] == 0: return

        gross_pnl = self._calculate_pnl(self.position['size'], exit_price)
        exit_value = self.position['size'] * exit_price
        exit_commission = exit_value * self.config.get('transaction_rate', 0.00065)
        net_pnl = gross_pnl - self.position['commission'] - exit_commission

        self.balance += self.position['value'] + net_pnl
        self.total_pnl += net_pnl
        self.total_commission += self.position['commission'] + exit_commission
        self.total_trades += 1
        if net_pnl > 0: self.win_trades += 1
        else: self.loss_trades += 1

        trade_record = {
            **self.position,
            'exit_price': exit_price,
            'exit_step': current_step,
            'pnl': net_pnl
        }
        self.trade_history.append(trade_record)
        self.position = self._create_empty_position()

    def update_net_worth(self, price: float):
        """
        Updates the total portfolio value (net worth) based on the current asset price.
        Also tracks peak net worth and maximum drawdown.
        """
        self.prev_net_worth = self.net_worth

        if self.position['side'] != 0:
            unrealized_pnl = self._calculate_pnl(self.position['size'], price)
            self.net_worth = self.balance + self.position['value'] + unrealized_pnl
        else:
            self.net_worth = self.balance

        self.peak_net_worth = max(self.peak_net_worth, self.net_worth)
        drawdown = (self.peak_net_worth - self.net_worth) / self.peak_net_worth if self.peak_net_worth > 0 else 0
        self.max_drawdown = max(self.max_drawdown, drawdown)

    def check_sl_tp(self, current_step: int, high: float, low: float) -> Tuple[bool, bool]:
        """
        Checks if stop-loss or take-profit levels were hit during the last time step.

        Returns:
            A tuple (stopped, targeted) indicating if an SL or TP was triggered.
        """
        if self.position['side'] == 0: return False, False

        stopped, targeted = False, False
        if self.position['side'] == 1:
            if low <= self.position['stop_price']: stopped = True
            elif high >= self.position['target_price']: targeted = True
        elif self.position['side'] == -1:
            if high >= self.position['stop_price']: stopped = True
            elif low <= self.position['target_price']: targeted = True

        if stopped:
            self.total_sl_exits += 1
            self.close_position(current_step, self.position['stop_price'])
        elif targeted:
            self.total_tp_exits += 1
            self.close_position(current_step, self.position['target_price'])

        return stopped, targeted

    def create_position_state(self, current_step: int, current_price: float) -> np.ndarray:
        """
        Creates a discretized state vector representing the current portfolio status.
        This is a key part of the agent's observation.

        Returns:
            A NumPy array of integers representing the discretized state.
        """
        state = np.zeros(4, dtype=np.int32)
        if self.position['side'] == 0:
            return state
        else:
            if self.config['trading_mode'] == 'dual':
                state[0] = 1 if self.position['side'] == 1 else 2
            
            price_diff = (current_price - self.position['entry_price']) / self.position['entry_price']
            price_diff_signed = price_diff * self.position['side']
            state[1] = np.digitize(price_diff_signed, bins=self.config['price_diff_bins'])

            time_in_pos = current_step - self.position['entry_step']
            state[2] = np.digitize(time_in_pos, bins=self.config['time_bins'])

            sl_distance = abs(current_price - self.position['stop_price']) / current_price if current_price > 0 else 0
            state[3] = np.digitize(sl_distance, bins=self.config['sl_distance_bins'])
            
        return state