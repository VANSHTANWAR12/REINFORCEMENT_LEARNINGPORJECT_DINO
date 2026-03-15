

from stable_baselines3 import DQN
from dino_env import DinoEnv

env = DinoEnv()

model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.001,
)

model.learn(total_timesteps=200000)

model.save("dino_ai")