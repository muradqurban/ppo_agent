# PPO-Trading-Agent: A Deep Reinforcement Learning Agent for Financial Markets

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=for-the-badge&logo=pytorch)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)

**PPO-Trading-Agent** is a high-performance framework for training an autonomous trading agent using Deep Reinforcement Learning. It leverages the **Proximal Policy Optimization (PPO)** algorithm to learn profitable trading strategies directly from historical market data.

The project is designed with a focus on modularity, performance, and professionalism, making it an ideal showcase of modern RL and software engineering practices. The agent learns to make decisions (`long`, `short`, `hold`, `close`) by interacting with a realistic, simulated trading environment.

*A placeholder for a cool GIF or image showing the agent's performance graph.*
![Agent Performance Graph](https://i.imgur.com/your-image-link.png) 

## Table of Contents
- [Key Features](#key-features)
- [Project Architecture](#project-architecture)
- [How It Works](#how-it-works)
- [Setup and Installation](#setup-and-installation)
- [How to Run Training](#how-to-run-training)
- [Configuration and Hyperparameters](#configuration-and-hyperparameters)
- [Next Steps & Future Work](#next-steps--future-work)

## Key Features

- **State-of-the-Art Algorithm:** Implements the **Proximal Policy Optimization (PPO)** algorithm, known for its stability and performance, with **Generalized Advantage Estimation (GAE)**.
- **Realistic Simulation:** The trading environment (`TradingEnvironment`) simulates real-world conditions, including commissions, stop-loss/take-profit mechanics, and market volatility.
- **Hybrid Input Processing:** The agent's neural network (`ActorCriticAgent`) intelligently processes both **continuous** market data (via an MLP) and **categorical** position states (via Embedding layers).
- **Parallel Training:** Utilizes a multi-environment wrapper to train on multiple financial instruments (e.g., different cryptocurrencies) in parallel, significantly improving data efficiency.
- **Highly Modular and Configurable:** The entire project is driven by a central `config.py` file. Experiment with different symbols, hyperparameters, or agent architectures just by editing one file.
- **Professional Tooling:** Includes built-in support for **TensorBoard** logging, reproducible seeding, learning rate annealing, and robust checkpointing.

## Project Architecture

The framework is cleanly separated into distinct, single-responsibility components, making it easy to understand, maintain, and extend.

```
ppo-trading-agent/
├── data/                    # Directory for raw CSV market data
├── runs/                    # Output directory for all training runs
│   └── {RUN_NAME}/
│       ├── logs/            # TensorBoard logs
│       └── {EXP_NAME}.pth   # Saved model weights
├── agent.py                 # The Actor-Critic neural network architecture
├── config.py                # Central configuration for ALL settings
├── environment.py           # The Gymnasium-compliant trading environment
├── portfolio_manager.py     # Core logic for trade execution and state tracking
├── main.py                  # Main entry point to start the training process
├── ppo.py                   # The core PPO algorithm implementation
├── all_features.json        # Defines market features for the agent
└── requirements.txt         # Project dependencies
```

## How It Works

The project operates on the principles of Reinforcement Learning:

1.  **The Environment (`TradingEnvironment`)**: Presents the **Agent** with an `observation` of the current market state (e.g., recent price data, indicators) and its own position (e.g., in a long trade, time in trade).
2.  **The Agent (`ActorCriticAgent`)**: Based on the `observation`, the agent's **Actor** network chooses an `action` (e.g., HOLD, OPEN_LONG, CLOSE).
3.  **Interaction**: The `action` is sent to the **Environment**, which simulates the trade.
4.  **Feedback**: The **Environment** calculates a `reward` signal (positive for profitable moves, negative for losses) and returns it to the agent along with the `next_observation`.
5.  **Learning (`PPO`)**: The agent uses the `(observation, action, reward, next_observation)` tuple to update its neural network. The **Critic** network learns to better predict the long-term value of states, helping the **Actor** learn a more profitable policy.

This loop repeats for millions of timesteps, allowing the agent to gradually discover and refine complex trading strategies.

## Setup and Installation

Follow these steps to set up the project locally.

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/your-username/ppo-trading-agent.git
    cd ppo-trading-agent
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run Training

1.  **Prepare Your Data:**
    - Place your historical market data in the `data/` directory. The structure should be `data/SYMBOL/SYMBOL_1m_data.csv`.
    - Ensure your CSV files contain the features defined in `all_features.json`.

2.  **Configure the Run:**
    - Open `config.py` and adjust the settings. At a minimum, update the `SYMBOLS` list to match your data files.
    - You can also tweak hyperparameters like `LEARNING_RATE`, `NUM_ROLLOUT_STEPS`, and the agent's network size.

3.  **Start Training:**
    - Run the main script from your terminal:
    ```bash
    python main.py
    ```

4.  **Monitor Progress:**
    - Training progress will be printed to the console.
    - To view detailed metrics, run TensorBoard:
    ```bash
    tensorboard --logdir runs
    ```

## Configuration and Hyperparameters

All key parameters are centralized in `config.py` for easy experimentation. Main sections include:

-   **`PROJECT & LOGGING`**: Defines experiment names, output paths, and logging settings.
-   **`ENVIRONMENT CONFIG`**: Controls the behavior of the trading simulation (symbols, trading mode, initial balance, risk management).
-   **`AGENT ARCHITECTURE`**: Defines the neural network's size and embedding dimensions.
-   **`PPO ALGORITHM HYPERPARAMETERS`**: The core PPO settings that control the learning process (e.g., `GAMMA`, `GAE_LAMBDA`, `UPDATE_EPOCHS`).

## Next Steps & Future Work

This framework provides a solid foundation that can be extended in many ways:

-   [ ] **Implement a Testing Script:** A dedicated `test.py` to evaluate a trained agent on unseen data and generate performance reports/visualizations.
-   [ ] **Advanced Feature Engineering:** Integrate more sophisticated market features or use techniques like attention layers to process market data.
-   [ ] **Continuous Action Spaces:** Adapt the agent to output continuous action values (e.g., what percentage of the portfolio to invest).
-   [ ] **Hyperparameter Optimization:** Use tools like Optuna or Ray Tune to systematically find the best hyperparameters.

---
*This project was developed as a portfolio piece to demonstrate skills in Deep Reinforcement Learning, software architecture, and financial engineering.*