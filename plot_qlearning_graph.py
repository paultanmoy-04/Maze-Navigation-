import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("qlearning_train_log.csv")

# Plot
plt.figure()
plt.plot(df["Episode"], df["TotalReward"])
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Reward vs Episode (Q-Learning Maze Navigation)")
plt.grid(True)

plt.show()
