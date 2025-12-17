import pygame
import numpy as np
from maze_env import MazeEnv

# --------------------
# Levels
# --------------------
LEVEL_1 = {"size": 15, "walls": 30, "name": "Level 1"}
LEVEL_2 = {"size": 15, "walls": 35, "name": "Level 2 (Tie-Breaker)"}

CELL = 35
SEED = 42

# --------------------
# Load AI model
# --------------------
Q = np.load("q_table_curriculum.npy")

# --------------------
# Pygame setup
# --------------------
pygame.init()
font = pygame.font.SysFont(None, 28)
clock = pygame.time.Clock()

WHITE = (255,255,255)
BLACK = (0,0,0)
BLUE  = (50,100,255)
GREEN = (0,255,0)
RED   = (255,0,0)
GRID  = (150,150,150)

# --------------------
# Draw maze
# --------------------
def draw_maze(env, screen, offset_x, size):
    for x in range(size):
        for y in range(size):
            rect = pygame.Rect(offset_x + y * CELL, x * CELL, CELL, CELL)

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
# Play one level
# --------------------
def play_level(level):
    SIZE = level["size"]
    WALLS = level["walls"]

    env_human = MazeEnv(size=SIZE, num_random_walls=WALLS, seed=SEED)
    env_ai    = MazeEnv(size=SIZE, num_random_walls=WALLS, seed=SEED)

    screen = pygame.display.set_mode((SIZE * CELL * 2 + 40, SIZE * CELL))
    pygame.display.set_caption(level["name"])

    human_state = env_human.reset()
    ai_state = env_ai.reset()

    human_steps = 0
    ai_steps = 0
    human_done = False
    ai_done = False

    running = True
    while running:
        clock.tick(10)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    exit()

                if not human_done:
                    if event.key == pygame.K_UP:
                        human_state, _, human_done = env_human.step(0)
                        human_steps += 1
                    elif event.key == pygame.K_DOWN:
                        human_state, _, human_done = env_human.step(1)
                        human_steps += 1
                    elif event.key == pygame.K_LEFT:
                        human_state, _, human_done = env_human.step(2)
                        human_steps += 1
                    elif event.key == pygame.K_RIGHT:
                        human_state, _, human_done = env_human.step(3)
                        human_steps += 1

        if not ai_done:
            x, y = ai_state
            action = np.argmax(Q[x, y])
            ai_state, _, ai_done = env_ai.step(action)
            ai_steps += 1

        screen.fill(WHITE)
        draw_maze(env_human, screen, 0, SIZE)
        draw_maze(env_ai, screen, SIZE * CELL + 40, SIZE)

        screen.blit(font.render(f"Human: {human_steps}", True, BLACK), (10, SIZE * CELL - 30))
        screen.blit(font.render(f"AI: {ai_steps}", True, BLACK),
                    (SIZE * CELL + 50, SIZE * CELL - 30))

        pygame.display.update()

        if human_done and ai_done:
            running = False

    pygame.time.delay(1500)
    return human_steps, ai_steps

# --------------------
# Competition Logic
# --------------------
print("\n🎮 HUMAN vs AI – RULE-BASED COMPETITION")

# ---- Level 1 ----
h1, a1 = play_level(LEVEL_1)
print(f"\nLevel 1 Result → Human: {h1}, AI: {a1}")

if h1 < a1:
    print("🏆 WINNER DECIDED IN LEVEL 1: HUMAN win the competition 🎉")
elif a1 < h1:
    print("🤖 WINNER DECIDED IN LEVEL 1: AI win the competition 🎉")
else:
    print("🤝 DRAW in Level 1 → Playing Level 2")

    # ---- Level 2 (Tie-breaker) ----
    h2, a2 = play_level(LEVEL_2)
    print(f"\nLevel 2 Result → Human: {h2}, AI: {a2}")

    if h2 < a2:
        print("🏆 FINAL WINNER: HUMAN win the competition 🎉")
    elif a2 < h2:
        print("🤖 FINAL WINNER: AI win the competition 🎉")
    else:
        print("🤝 FINAL RESULT: DRAW the competition. ")

pygame.quit()
