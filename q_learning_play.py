import numpy as np
import pygame
from maze_env import MazeEnv

# --------------------
# Setup (FIXED)
# --------------------
SIZE = 15
CELL = 35

pygame.init()
screen = pygame.display.set_mode((SIZE * CELL, SIZE * CELL))
pygame.display.set_caption("Maze - Q Learning (SIZE=15)")

WHITE = (255,255,255)
BLACK = (0,0,0)
BLUE  = (50,100,255)
GREEN = (0,255,0)
RED   = (255,0,0)
GRID  = (150,150,150)

env = MazeEnv(
    size=SIZE,
    num_random_walls=30,
    seed=42,
    regenerate_on_reset=False
)

# --------------------
# Load Q-table
# --------------------
Q = np.load("q_table_maze.npy")

# --------------------
# Draw Maze
# --------------------
def draw():
    for x in range(SIZE):
        for y in range(SIZE):
            rect = pygame.Rect(y * CELL, x * CELL, CELL, CELL)

            if (x, y) == env.start:
                color = GREEN
            elif (x, y) == env.goal:
                color = RED
            elif (x, y) in env.walls:
                color = BLACK
            elif (x, y) == env.agent_pos:
                color = BLUE
            else:
                color = WHITE

            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, GRID, rect, 1)

# --------------------
# Play
# --------------------
def play():
    state = env.reset()
    steps = 0

    while steps < 400:
        x, y = state
        action = np.argmax(Q[x, y])
        state, _, done = env.step(action)
        steps += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        screen.fill(WHITE)
        draw()
        pygame.display.update()
        pygame.time.delay(60)

        if done:
            print(f"\n🏆 Goal reached in {steps} steps!")
            pygame.time.delay(2000)
            return

    print("\n⚠ Agent failed — try more training")

play()
pygame.quit()
