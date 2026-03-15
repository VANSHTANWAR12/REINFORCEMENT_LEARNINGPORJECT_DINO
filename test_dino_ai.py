from stable_baselines3 import DQN
from dino_env import DinoEnv
import time

env = DinoEnv()

model = DQN.load("dino_ai")

obs, _ = env.reset()

while True:

    action, _ = model.predict(obs)

    obs, reward, done, _, _ = env.step(action)

    print("State:", obs, "Action:", action, "Reward:", reward)

    time.sleep(0.05)

    if done:
        print("Game Over - restarting")
        obs, _ = env.reset()