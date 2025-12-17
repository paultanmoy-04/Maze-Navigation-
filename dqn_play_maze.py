import pygame
import torch
import torch.nn as nn
from maze_env import MazeEnv

# --------------------
# Settings
# --------------------
SIZE = 15
WALLS = 30
CELL = 35

env = MazeEnv(size=SIZE, num_random_walls=WALLS, seed=42)

# --------------------
# DQN Model
# --------------------
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        return self.net(x)

model = DQN()
model.load_state_dict(torch.load("maze_dqn_fixed.pth", map_location="cpu"))
model.eval()

def state_to_tensor(state):
    return torch.tensor([state[0] / SIZE, state[1] / SIZE], dtype=torch.float32)

# --------------------
# Pygame setup
# --------------------
pygame.init()
screen = pygame.display.set_mode((SIZE * CELL, SIZE * CELL))
pygame.display.set_caption("Maze - DQN Agent")

WHITE = (255,255,255)
BLACK = (0,0,0)
BLUE  = (50,100,255)
GREEN = (0,255,0)
RED   = (255,0,0)
GRID  = (150,150,150)

# --------------------
# Draw
# --------------------
def draw():
    for x in range(SIZE):
        for y in range(SIZE):
            rect = pygame.Rect(y * CELL, x * CELL, CELL, CELL)
            if (x,y) == env.start: color = GREEN
            elif (x,y) == env.goal: color = RED
            elif (x,y) in env.walls: color = BLACK
            elif (x,y) == env.agent_pos: color = BLUE
            else: color = WHITE

            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, GRID, rect, 1)

# --------------------
# Play
# --------------------
state = env.reset()
steps = 0
running = True

while running and steps < 400:
    with torch.no_grad():
        action = torch.argmax(model(state_to_tensor(state))).item()

    state, _, done = env.step(action)
    steps += 1

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill(WHITE)
    draw()
    pygame.display.update()
    pygame.time.delay(60)

    if done:
        print(f"🏆 DQN reached goal in {steps} steps!")
        pygame.time.delay(2000)
        break

pygame.quit()
