import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("dqn_train.csv")

# Plot raw reward
plt.figure()
plt.plot(df["Episode"], df["TotalReward"])
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Reward vs Episode (DQN Maze Navigation)")
plt.grid(True)
plt.show()