## 🧠 Maze Navigation using Reinforcement Learning
Q-Learning, Deep Q-Network (DQN), and Human vs AI

This project implements a custom grid-based Maze Navigation environment and solves it using Reinforcement Learning techniques, namely Tabular Q-Learning and Deep Q-Networks (DQN).
The project also includes human gameplay, Human vs AI competition, and training performance visualization.

## 📌 Project Features

Custom solvable maze environment (no dead-end mazes)

Tabular Q-Learning with curriculum learning

Deep Q-Network (DQN) using PyTorch

Reward shaping for faster convergence

Human play mode using keyboard

Human vs AI competition

Reward vs Episode training plots

Full Pygame visualization

## 🗂️ Project Structure
```text
├── maze_env.py                 # Custom maze environment (core file)
│
├── q_learning_train.py         # Train Q-learning agent (with curriculum learning)
├── q_learning_play.py          # Play maze using trained Q-table
│
├── dqn_train_maze.py           # Train Deep Q-Network (DQN)
├── dqn_play_maze.py            # Play maze using trained DQN model
│
├── maze_human_play.py          # Human-controlled maze navigation
├── human_vs_ai_qlearning.py    # Human vs Q-learning AI competition
│
├── plot_qlearning_graph.py     # Plot reward vs episode for Q-learning
├── plot_dqn_graph.py           # Plot reward vs episode for DQN
│
├── qlearning_train_log.csv     # Q-learning training rewards (generated)
├── dqn_train.csv               # DQN training rewards (generated)
│
├── q_table_curriculum.npy      # Trained Q-learning model (generated)
└──  maze_dqn_fixed.pth          # Trained DQN model (generated)
```
⚙️ Requirements

Install the required libraries before running the project:

pip install numpy pygame torch matplotlib pandas

## 🚀 How to Run the Project
### 1️⃣ Train Q-Learning Agent
python q_learning_train.py


Trains a Q-learning agent using curriculum learning

Saves:

q_table_curriculum.npy

qlearning_train_log.csv

### 2️⃣ Play with Q-Learning Agent
python q_learning_play.py


Loads the trained Q-table

AI navigates the maze automatically using Pygame

### 3️⃣ Train DQN Agent
python dqn_train_maze.py


Trains a Deep Q-Network using PyTorch

Uses experience replay and target networks

Saves:

maze_dqn_fixed.pth

dqn_train.csv

### 4️⃣ Play with DQN Agent
python dqn_play_maze.py


Loads the trained DQN model

AI navigates the maze visually

### 5️⃣ Human Play Mode
python maze_human_play.py


Controls:

⬆️ Up ⬇️ Down ⬅️ Left ➡️ Right

R → Reset

ESC → Quit

### 6️⃣ Human vs AI Competition
python human_vs_ai_qlearning.py


Human competes against trained Q-learning agent

Same maze configuration for fairness

Winner decided based on number of steps

Includes tie-breaker level

### 7️⃣ Plot Training Results
Q-Learning Reward Curve
python plot_qlearning_graph.py

DQN Reward Curve
python plot_dqn_graph.py

## 🧩 Environment Description

Grid-based maze of size 15 × 15

Start position: (0, 0)

Goal position: (14, 14)

Random walls with guaranteed solvability (BFS check)

State: Agent position (x, y)

Actions: Up, Down, Left, Right

Rewards:

+200 for reaching goal

-1 per step

-10 for hitting walls

Distance-based reward shaping during training

## 📊 Results Summary

Q-learning learns optimal paths using curriculum learning

DQN shows smoother and more stable convergence

AI agents outperform humans in complex mazes

Reward vs Episode plots demonstrate effective learning

## 🔮 Future Work

Larger or continuous maze environments

Dynamic or moving obstacles

Advanced RL algorithms (PPO, A2C, SAC)

Multi-agent navigation

Real-world robotic integration

## 👨‍💻 Authors

Team Name: BrainBots

Tanmoy Paul

Ashish Kumar Samantaray

Department of Computer Science
Ramakrishna Mission Vivekananda Educational and Research Institute

## 📜 License

This project is for academic and educational purposes.
