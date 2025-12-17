import pygame
from maze_env import MazeEnv

# --------------------
# Environment settings
# --------------------
SIZE = 15
CELL = 35

env = MazeEnv(
    size=SIZE,
    num_random_walls=25,
    seed=42,
    regenerate_on_reset=False
)

# --------------------
# Pygame setup
# --------------------
pygame.init()
screen = pygame.display.set_mode((SIZE * CELL, SIZE * CELL))
pygame.display.set_caption("Maze - Human Play")

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE  = (50, 100, 255)
GREEN = (0, 255, 0)
RED   = (255, 0, 0)
GRID  = (150, 150, 150)

clock = pygame.time.Clock()

# --------------------
# Draw maze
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
# Human play loop
# --------------------
def human_play():
    state = env.reset()
    steps = 0
    running = True

    print("\n🎮 HUMAN PLAY MODE")
    print("Controls:")
    print("  ↑  : Move Up")
    print("  ↓  : Move Down")
    print("  ←  : Move Left")
    print("  →  : Move Right")
    print("  R  : Reset")
    print("  ESC: Quit\n")

    while running:
        clock.tick(10)  # control speed

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_r:
                    state = env.reset()
                    steps = 0

                elif event.key == pygame.K_UP:
                    state, _, _ = env.step(0)
                    steps += 1

                elif event.key == pygame.K_DOWN:
                    state, _, _ = env.step(1)
                    steps += 1

                elif event.key == pygame.K_LEFT:
                    state, _, _ = env.step(2)
                    steps += 1

                elif event.key == pygame.K_RIGHT:
                    state, _, _ = env.step(3)
                    steps += 1

        screen.fill(WHITE)
        draw()
        pygame.display.update()

        if state == env.goal:
            print(f"🏆 You reached the goal in {steps} steps!")
            pygame.time.delay(2000)
            state = env.reset()
            steps = 0

    pygame.quit()

# --------------------
# Run
# --------------------
human_play()
