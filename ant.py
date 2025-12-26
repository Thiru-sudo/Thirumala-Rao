import pygame
import numpy as np
import random
import math

# ================== REPRODUCIBILITY ==================
random.seed(42)
np.random.seed(42)

# ================== WINDOW CONFIG ==================
WIDTH, HEIGHT = 1000, 800
FPS = 60

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Bio-Inspired Autonomous Navigation (FedEx Smart Project)")
clock = pygame.time.Clock()

font = pygame.font.SysFont(None, 24)
legend_font = pygame.font.SysFont(None, 22)

# ================== COLORS ==================
WHITE = (245, 245, 245)
BLACK = (30, 30, 30)
GREEN = (40, 170, 40)
BROWN = (170, 120, 70)
RED = (200, 60, 60)
GRAY = (140, 140, 140)

# ================== ENVIRONMENT ==================
CENTER = np.array([WIDTH // 2, HEIGHT // 2], dtype=float)
TARGET = np.array([WIDTH - 120, 120], dtype=float)

NUM_AGENTS = 12
NUM_HAZARDS = 2
NUM_OBSTACLES = 3

AGENT_SPEED = 2.0
HAZARD_SPEED = 2.6
SUN_NOISE_STD = 0.15

# ================== PHEROMONE FIELD ==================
GRID_SIZE = 120
pheromone = np.zeros((GRID_SIZE, GRID_SIZE))
PHEROMONE_DECAY = 0.995
PHEROMONE_DEPOSIT = 0.7

def to_grid(pos):
    gx = int(pos[0] / WIDTH * GRID_SIZE)
    gy = int(pos[1] / HEIGHT * GRID_SIZE)
    return np.clip(gx, 0, GRID_SIZE - 1), np.clip(gy, 0, GRID_SIZE - 1)

def distance(a, b):
    return np.linalg.norm(a - b)

# ================== AGENT ==================
class Agent:
    def __init__(self):
        self.pos = CENTER.copy()
        self.heading = random.uniform(0, 2 * math.pi)
        self.home_vector = np.zeros(2)

    def update(self):
        global pheromone

        # Sun compass with noise
        self.heading += random.gauss(0, SUN_NOISE_STD)
        direction = np.array([math.cos(self.heading), math.sin(self.heading)])

        # Pheromone sensing
        gx, gy = to_grid(self.pos)
        area = pheromone[max(gx-1,0):gx+2, max(gy-1,0):gy+2]
        if area.size > 0:
            idx = np.unravel_index(np.argmax(area), area.shape)
            grad = np.array(idx) - 1
            if np.linalg.norm(grad) > 0:
                grad = grad / np.linalg.norm(grad)
                direction = 0.6 * direction + 0.4 * grad

        # Attraction near target
        if distance(self.pos, TARGET) < 80:
            direction = TARGET - self.pos

        direction = direction / (np.linalg.norm(direction) + 1e-6)
        self.pos += AGENT_SPEED * direction
        self.home_vector += AGENT_SPEED * direction

        self.pos[0] = np.clip(self.pos[0], 0, WIDTH)
        self.pos[1] = np.clip(self.pos[1], 0, HEIGHT)

        gx, gy = to_grid(self.pos)
        pheromone[gx, gy] += PHEROMONE_DEPOSIT

    def draw(self):
        pygame.draw.circle(screen, BLACK, self.pos.astype(int), 3)

# ================== HAZARD ==================
class Hazard:
    def __init__(self):
        self.pos = np.random.rand(2) * [WIDTH, HEIGHT]

    def update(self, agents):
        if agents:
            target = min(agents, key=lambda a: distance(a.pos, self.pos))
            direction = target.pos - self.pos
            direction /= np.linalg.norm(direction) + 1e-6
            self.pos += HAZARD_SPEED * direction

        self.pos[0] %= WIDTH
        self.pos[1] %= HEIGHT
        agents[:] = [a for a in agents if distance(a.pos, self.pos) > 14]

    def draw(self):
        pygame.draw.circle(screen, RED, self.pos.astype(int), 12)
        label = font.render("Hazard", True, (0, 0, 0))
        screen.blit(label, (self.pos[0]-24, self.pos[1]-24))

# ================== OBSTACLE ==================
class Obstacle:
    def __init__(self):
        self.pos = np.random.rand(2) * [WIDTH, HEIGHT]
        self.radius = random.randint(30, 45)
        self.vel = np.random.uniform(-1.2, 1.2, 2)

    def update(self):
        self.pos += self.vel
        if self.pos[0] < 0 or self.pos[0] > WIDTH:
            self.vel[0] *= -1
        if self.pos[1] < 0 or self.pos[1] > HEIGHT:
            self.vel[1] *= -1

    def draw(self):
        pygame.draw.circle(screen, GRAY, self.pos.astype(int), self.radius)

# ================== LEGEND & METRICS ==================
def draw_legend():
    items = [
        ("Agent", BLACK),
        ("Hazard", RED),
        ("Obstacle", GRAY),
        ("Dock", GREEN),
        ("Target", BROWN),
    ]
    x, y = 10, HEIGHT - 130
    for i, (text, color) in enumerate(items):
        pygame.draw.circle(screen, color, (x+8, y+i*22+8), 6)
        screen.blit(legend_font.render(text, True, (0,0,0)), (x+22, y+i*22))

start_time = pygame.time.get_ticks()

def draw_metrics(agents, hazards, obstacles):
    t = (pygame.time.get_ticks() - start_time) // 1000
    lines = [
        f"Active Agents: {len(agents)}",
        f"Dynamic Hazards: {len(hazards)}",
        f"Obstacles: {len(obstacles)}",
        f"Time: {t}s"
    ]
    for i, txt in enumerate(lines):
        screen.blit(font.render(txt, True, (0,0,0)), (WIDTH-260, 10+i*22))

# ================== INIT ==================
agents = [Agent() for _ in range(NUM_AGENTS)]
hazards = [Hazard() for _ in range(NUM_HAZARDS)]
obstacles = [Obstacle() for _ in range(NUM_OBSTACLES)]

# ================== MAIN LOOP ==================
running = True
while running:
    clock.tick(FPS)
    screen.fill(WHITE)
    pheromone *= PHEROMONE_DECAY

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    for o in obstacles:
        o.update()
        o.draw()

    for h in hazards:
        h.update(agents)
        h.draw()

    for a in agents:
        a.update()
        a.draw()

    pygame.draw.circle(screen, GREEN, CENTER.astype(int), 14)
    screen.blit(font.render("Dock", True, (0,0,0)), (CENTER[0]-18, CENTER[1]+18))

    pygame.draw.circle(screen, BROWN, TARGET.astype(int), 16)
    screen.blit(font.render("Target", True, (0,0,0)), (TARGET[0]-22, TARGET[1]+18))

    draw_legend()
    draw_metrics(agents, hazards, obstacles)

    pygame.display.flip()

pygame.quit()
