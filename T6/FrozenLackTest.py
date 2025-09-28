import gymnasium as gym
import numpy as np
import time

# Load saved Q-table
q_table = np.load("frozenlake3.npy")

# Recreate the same environment
env = gym.make("FrozenLake-v1", render_mode="human", is_slippery=False)

# Run the trained agent
num_attempts = 10
max_steps = 100
total_rewards = 0

print("\nTesting saved Q-table...\n")

for attempt in range(num_attempts):
    state, info = env.reset()
    done = False
    episode_reward = 0

    for step in range(max_steps):
        action = np.argmax(q_table[state, :])  # choose best action
        state, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        time.sleep(0.1)  # slow down for visualization
        if terminated or truncated:
            break

    print(f"Attempt {attempt+1}: reward = {episode_reward}")
    total_rewards += episode_reward

print(f"\nAverage reward over {num_attempts} attempts: {total_rewards / num_attempts}")
env.close()
