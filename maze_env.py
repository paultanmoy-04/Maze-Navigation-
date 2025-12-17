import random
from collections import deque
from typing import Set, Tuple, Optional

class MazeEnv:
    """
    Square grid Maze environment.

    Coordinates are (x, y) with 0 <= x,y < size.
    Actions:
      0 - up (x-1)
      1 - down (x+1)
      2 - left (y-1)
      3 - right (y+1)

    Params:
      size: grid side length
      num_random_walls: number of randomly generated walls to add (in addition to fixed_walls)
      fixed_walls: an iterable of (x,y) coordinates to always keep as walls
      seed: random seed (int or None) for reproducibility
      regenerate_on_reset: if True, generate a new random wall configuration on each reset
      max_generation_attempts: how many times to try generating a solvable maze before giving up
    """
    def __init__(
        self,
        size: int = 20,
        num_random_walls: int = 40,
        fixed_walls: Optional[Set[Tuple[int,int]]] = None,
        seed: Optional[int] = None,
        regenerate_on_reset: bool = False,
        max_generation_attempts: int = 500
    ):
        self.size = int(size)
        self.start = (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        self.agent_pos = self.start

        # Fixed walls (guaranteed to be present)
        if fixed_walls is None:
            self.fixed_walls = {
                (1, 1),
                (2, 1),
                (3, 2),
                (4, 2)
            }
        else:
            self.fixed_walls = set(fixed_walls)

        self.num_random_walls = int(num_random_walls)
        self.seed = seed
        self.rng = random.Random(seed)
        self.regenerate_on_reset = bool(regenerate_on_reset)
        self.max_generation_attempts = int(max_generation_attempts)

        # Final wall set
        self.walls = set()
        # Generate initial walls (ensures solvable)
        self._generate_walls()

    # -------------------------
    # Environment interaction
    # -------------------------
    def reset(self):
        """Reset agent position; optionally regenerate walls."""
        if self.regenerate_on_reset:
            self._generate_walls()
        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action: int):
        """
        Take a step.
        Returns: (new_pos, reward, done)
        """
        x, y = self.agent_pos

        # action mapping
        if action == 0 and x > 0:
            x -= 1  # up
        elif action == 1 and x < self.size - 1:
            x += 1  # down
        elif action == 2 and y > 0:
            y -= 1  # left
        elif action == 3 and y < self.size - 1:
            y += 1  # right

        new_pos = (x, y)

        # Hit wall = penalty and don't move
        if new_pos in self.walls:
            reward = -10
            new_pos = self.agent_pos
        else:
            reward = -1

        self.agent_pos = new_pos

        done = False
        if new_pos == self.goal:
            reward = +200
            done = True

        return new_pos, reward, done

    # -------------------------
    # Wall generation & checks
    # -------------------------
    def _generate_walls(self):
        """Generate walls: fixed + random, ensure solvable path from start to goal."""
        attempts = 0
        target_random = min(self.num_random_walls, self.size * self.size - 2 - len(self.fixed_walls))
        # forbidden cells where walls are not allowed
        forbidden = {self.start, self.goal} | set(self.fixed_walls)

        while attempts < self.max_generation_attempts:
            attempts += 1
            walls = set(self.fixed_walls)  # start from fixed
            # Fill random walls
            while len(walls) < len(self.fixed_walls) + target_random:
                x = self.rng.randrange(self.size)
                y = self.rng.randrange(self.size)
                cell = (x, y)
                if cell in forbidden:
                    continue
                walls.add(cell)

            # Check solvability
            if self._is_solvable(walls):
                self.walls = walls
                # keep agent at start after re-gen
                self.agent_pos = self.start
                return

            # otherwise try again (with different random draws)
            # small tweak to change RNG state for next attempt
            self.rng.seed(None)

        # If we exit loop without a solvable maze, fall back:
        # keep only fixed walls and warn
        self.walls = set(self.fixed_walls)
        print(f"Warning: Couldn't generate a solvable maze with {self.num_random_walls} random walls "
              f"after {self.max_generation_attempts} attempts. Falling back to fixed walls only.")

    def _is_solvable(self, walls: Set[Tuple[int,int]]) -> bool:
        """Simple BFS from start to goal avoiding walls. Returns True if path exists."""
        sx, sy = self.start
        gx, gy = self.goal

        if self.start in walls or self.goal in walls:
            return False

        visited = [[False] * self.size for _ in range(self.size)]
        q = deque([self.start])
        visited[sx][sy] = True

        while q:
            x, y = q.popleft()
            if (x, y) == self.goal:
                return True

            for nx, ny in [(x-1,y), (x+1,y), (x,y-1), (x,y+1)]:
                if 0 <= nx < self.size and 0 <= ny < self.size and not visited[nx][ny] and (nx,ny) not in walls:
                    visited[nx][ny] = True
                    q.append((nx, ny))

        return False

    # -------------------------
    # Utility
    # -------------------------
    def render(self, show_agent: bool = True):
        """ASCII render of the grid. G = goal, S = start, A = agent, # = wall, . = free"""
        rows = []
        for x in range(self.size):
            row = []
            for y in range(self.size):
                cell = (x, y)
                if cell == self.agent_pos and show_agent:
                    row.append("A")
                elif cell == self.start:
                    row.append("S")
                elif cell == self.goal:
                    row.append("G")
                elif cell in self.walls:
                    row.append("#")
                else:
                    row.append(".")
            rows.append("".join(row))
        # print top-to-bottom as rows (x increasing)
        print("\n".join(rows))

    def sample_random_action(self):
        """Return a random valid action (0..3)."""
        return self.rng.randrange(4)

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # small test
    env = MazeEnv(size=10, num_random_walls=20, seed=42, regenerate_on_reset=False)
    print("Initial maze (S=start, G=goal, A=agent):")
    env.render()

    # try a few random steps
    for i in range(10):
        a = env.sample_random_action()
        pos, rew, done = env.step(a)
        print(f"step {i}: action={a} -> pos={pos} reward={rew} done={done}")
        if done:
            break
    print("\nFinal maze state:")
    env.render()
