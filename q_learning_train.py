import numpy as np
import random
from maze_env import MazeEnv
import csv

# --------------------
# Multi-level Curriculum (CREATIVE PART)
# --------------------
CURRICULUM = [
    {"size": 15, "walls": 25, "episodes": 3000},
    {"size": 15, "walls": 30, "episodes": 4000},  # FINAL TARGET
]

MAX_STEPS = 300
ALPHA = 0.1
GAMMA = 0.99
EPSILON = 0.8
EPSILON_DECAY = 0.99
MIN_EPSILON = 0.1
N_ACTIONS = 4

# --------------------
# Helper functions
# --------------------
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def choose_action(Q, state, epsilon):
    x, y = state
    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)
    return np.argmax(Q[x, y])

# --------------------
# Curriculum Training
# --------------------
print("\n🚀 Q-Learning with MULTI-LEVEL Curriculum\n")

Q = None
epsilon = EPSILON

for level, cfg in enumerate(CURRICULUM, start=1):
    SIZE = cfg["size"]
    WALLS = cfg["walls"]
    EPISODES = cfg["episodes"]

    print(f"\n📘 Level {level}")
    print(f"   Maze size = {SIZE}×{SIZE}")
    print(f"   Walls     = {WALLS}")
    print(f"   Episodes  = {EPISODES}")

    env = MazeEnv(
        size=SIZE,
        num_random_walls=WALLS,
        seed=42,
        regenerate_on_reset=False
    )

    # Expand Q-table if maze grows
    if Q is None:
        Q = np.ones((SIZE, SIZE, N_ACTIONS)) * 5
    else:
        old_size = Q.shape[0]
        new_Q = np.ones((SIZE, SIZE, N_ACTIONS)) * 5
        new_Q[:old_size, :old_size] = Q
        Q = new_Q
    
    with open("qlearning_train_log.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Episode", "TotalReward"])

        for episode in range(1,EPISODES+1):
            state = env.reset()
            total_reward = 0

            for step in range(MAX_STEPS):
                x, y = state
                action = choose_action(Q, state, epsilon)

                next_state, reward, done = env.step(action)

                # ---------- Reward Shaping ----------
                if manhattan(next_state, env.goal) < manhattan(state, env.goal):
                    reward += 5
                else:
                    reward -= 2

                nx, ny = next_state

                Q[x, y, action] += ALPHA * (
                    reward + GAMMA * np.max(Q[nx, ny]) - Q[x, y, action]
                )

                state = next_state
                total_reward += reward

                if done:
                    break

            epsilon = max(MIN_EPSILON, epsilon * EPSILON_DECAY)
            writer.writerow([episode, total_reward])
            if episode % 300 == 0 or episode == EPISODES:
                print(f"   Episode {episode:4d} | Reward {total_reward:7.1f}")

print("\n🎉 Curriculum training complete!")
np.save("q_table_curriculum.npy", Q)
print("💾 Saved final model as q_table_curriculum.npy\n")
