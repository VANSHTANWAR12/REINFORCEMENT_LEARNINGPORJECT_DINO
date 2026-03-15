import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random


class DinoEnv(gym.Env):

    def __init__(self):

        super(DinoEnv, self).__init__()

        self.observation_space = spaces.Box(
            low=np.array([0, -50, 0]),
            high=np.array([300, 50, 1000]),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(2)

        self.reset()

    def reset(self, seed=None, options=None):

        self.dino_y = 200
        self.velocity = 0
        self.obstacle_x = random.randint(400, 800)

        state = np.array([self.dino_y, self.velocity, self.obstacle_x], dtype=np.float32)

        return state, {}

    def step(self, action):

        reward = 1
        done = False

        if action == 1 and self.dino_y == 200:
            self.velocity = -12

        self.velocity += 1
        self.dino_y += self.velocity

        if self.dino_y > 200:
            self.dino_y = 200
            self.velocity = 0

        self.obstacle_x -= 10

        if self.obstacle_x < 0:
            self.obstacle_x = random.randint(400, 800)
            reward += 10

        if abs(self.obstacle_x - 80) < 40 and self.dino_y > 160:
            reward = -100
            done = True

        state = np.array([self.dino_y, self.velocity, self.obstacle_x], dtype=np.float32)

        return state, reward, done, False, {}