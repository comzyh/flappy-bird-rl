import gymnasium as gym
import flappy_bird_gymnasium
from stable_baselines3 import DQN

env = gym.make("FlappyBird-v0", render_mode="human")
model = DQN.load("flappy_dqn")

obs, _ = env.reset()

while True:
    action, _ = model.predict(obs)
    obs, reward, done, truncated, _ = env.step(action)
    if done or truncated:
        obs, _ = env.reset()
