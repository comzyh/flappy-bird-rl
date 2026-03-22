import flappy_bird_gymnasium
import gymnasium as gym
from stable_baselines3 import DQN

env = gym.make("FlappyBird-v0")

model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=1e-4,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=32,
)

model.learn(total_timesteps=200_000)

model.save("flappy_dqn")
