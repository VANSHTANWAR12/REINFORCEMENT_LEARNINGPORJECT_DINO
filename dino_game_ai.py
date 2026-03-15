import os
import pygame
import sys
import random
import numpy as np
from stable_baselines3 import DQN

pygame.init()

WIDTH = 900
HEIGHT = 300

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Dino RL")

clock = pygame.time.Clock()

WHITE = (255,255,255)
BLACK = (0,0,0)


def load_model(path="dino_ai"):
    if not (os.path.exists(path) or os.path.exists(path + ".zip")):
        raise FileNotFoundError(
            f"Model '{path}' not found. Run 'python train_dino_ai.py' first to create it."
        )
    try:
        model = DQN.load(path)
        print(f"Loaded existing model '{path}'.")
        return model
    except Exception as err:
        raise RuntimeError(
            f"Failed to load model '{path}': {err}.\n" \
            "Delete/rename model file and retrain with 'python train_dino_ai.py'."
        )

try:
    model = load_model()
except Exception as e:
    print(e)
    pygame.quit()
    sys.exit(1)

dino = pygame.Rect(80,200,40,40)

velocity = 0
gravity = 1

obstacles = []

game_speed = 8
score = 0


def spawn_obstacle():

    height = random.randint(30,60)
    width = random.randint(20,40)

    obstacle = pygame.Rect(
        WIDTH + random.randint(0,200),
        240 - height,
        width,
        height
    )

    obstacles.append(obstacle)

def get_state():

    if len(obstacles) > 0:
        closest = obstacles[0]
        distance = closest.x - dino.x
    else:
        distance = 500

    state = np.array([dino.y, velocity, distance], dtype=np.float32)

    return state


spawn_timer = 0

while True:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    state = get_state()
    action, _ = model.predict(state)

    if action == 1 and dino.y == 200:
        velocity = -12

    velocity += gravity
    dino.y += velocity

    if dino.y >= 200:
        dino.y = 200
        velocity = 0

    spawn_timer += 1

    if spawn_timer > random.randint(60,120):
        spawn_obstacle()
        spawn_timer = 0

    for obstacle in obstacles:

        obstacle.x -= game_speed

    obstacles = [o for o in obstacles if o.x > -50]

    for obstacle in obstacles:

        if dino.colliderect(obstacle):

            print("AI crashed. Score:", score)

            obstacles.clear()
            dino.y = 200
            velocity = 0
            game_speed = 8
            score = 0

    score += 1

    if score % 200 == 0:
        game_speed += 0.5

    screen.fill(WHITE)

    pygame.draw.rect(screen, BLACK, dino)

    for obstacle in obstacles:
        pygame.draw.rect(screen, BLACK, obstacle)

    pygame.display.update()

    clock.tick(60)