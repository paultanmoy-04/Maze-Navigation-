import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from maze_env import MazeEnv
import csv

# --------------------
# Hyperparameters
# --------------------
SIZE = 15
WALLS = 30
EPISODES = 2000
MAX_STEPS = 300

GAMMA = 0.99
LR = 0.001
BATCH_SIZE = 64
MEMORY_SIZE = 50000

EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.1
TARGET_UPDATE = 20

WARMUP_STEPS = 1000
TRAIN_EVERY = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------
# Environment
# --------------------
env = MazeEnv(size=SIZE, num_random_walls=WALLS, seed=42)
N_ACTIONS = 4
STATE_DIM = 2

# --------------------
# DQN Model
# --------------------
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, N_ACTIONS)
        )

    def forward(self, x):
        return self.net(x)

def state_to_tensor(state):
    return torch.tensor(
        [state[0] / SIZE, state[1] / SIZE],
        dtype=torch.float32
    ).to(DEVICE)

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# --------------------
# Setup
# --------------------
policy_net = DQN().to(DEVICE)
target_net = DQN().to(DEVICE)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = deque(maxlen=MEMORY_SIZE)

epsilon = EPSILON
global_step = 0

# 🔴 CSV FILE SETUP
with open("dqn_train.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Episode", "TotalReward"])

    # --------------------
    # Training Loop
    # --------------------
    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0

        for step in range(MAX_STEPS):
            global_step += 1

            if random.random() < epsilon:
                action = random.randint(0, N_ACTIONS - 1)
            else:
                with torch.no_grad():
                    action = torch.argmax(
                        policy_net(state_to_tensor(state))
                    ).item()

            next_state, reward, done = env.step(action)

            # Reward shaping
            old_dist = manhattan(state, env.goal)
            new_dist = manhattan(next_state, env.goal)
            reward += (old_dist - new_dist) * 10

            if next_state == state:
                reward -= 5

            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= WARMUP_STEPS and global_step % TRAIN_EVERY == 0:
                batch = random.sample(memory, BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.stack([state_to_tensor(s) for s in states])
                next_states = torch.stack([state_to_tensor(s) for s in next_states])
                actions = torch.tensor(actions).unsqueeze(1).to(DEVICE)
                rewards = torch.tensor(rewards, dtype=torch.float32).to(DEVICE)
                dones = torch.tensor(dones, dtype=torch.float32).to(DEVICE)

                q_values = policy_net(states).gather(1, actions).squeeze()
                next_q = target_net(next_states).max(1)[0]
                target = rewards + GAMMA * next_q * (1 - dones)

                loss = nn.MSELoss()(q_values, target.detach())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        epsilon = max(MIN_EPSILON, epsilon * EPSILON_DECAY)

        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # 🔴 WRITE CSV ROW
        writer.writerow([episode + 1, total_reward])

        if episode % 100 == 0:
            print(f"Episode {episode:4d} | Reward {total_reward:7.1f} | ε={epsilon:.3f}")

torch.save(policy_net.state_dict(), "maze_dqn_fixed.pth")
env.close()

print("\n✅ Training done")
print("✅ dqn_reward_vs_episode.csv saved")
print("✅ maze_dqn_fixed.pth saved")
