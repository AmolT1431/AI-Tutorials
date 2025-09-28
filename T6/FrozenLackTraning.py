import gymnasium as gym
import numpy as np
import time
import os

# Create environment
env = gym.make("FrozenLake-v1", render_mode="human", is_slippery=False)

# Q-learning settings
state_space_size = env.observation_space.n
action_space_size = env.action_space.n
q_table = np.zeros((state_space_size, action_space_size))

model_file = "frozenlake3.npy"

# Load model if exists
if os.path.exists(model_file):
    print("Loading trained Q-table...")
    q_table = np.load(model_file)
else:
    print("Training new Q-table...")

    num_episodes = 100
    max_steps = 100
    learning_rate = 0.15
    discount_rate = 0.95
    exploration_rate = 1.0
    min_exploration_rate = 0.01
    exploration_decay_rate = 0.05  # Faster decay for quicker exploitation


    # Training loop
    for episode in range(num_episodes):
        state, info = env.reset()
        done = False

        for step in range(max_steps):
            # Exploration-exploitation
            if np.random.rand() < exploration_rate:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state, :])

            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Q-learning update
            q_table[state, action] = (1 - learning_rate) * q_table[state, action] + \
                learning_rate * (reward + discount_rate * np.max(q_table[new_state, :]))

            state = new_state
            if done:
                break

        # Decay exploration rate quickly
        exploration_rate = max(min_exploration_rate, exploration_rate * (1 - exploration_decay_rate))

    # Save trained Q-table
    np.save(model_file, q_table)
    print("Training finished and Q-table saved!")

# Test the trained agent
state, info = env.reset()
done = False
total_rewards = 0

print("\nTesting trained agent...\n")
for step in range(20):
    action = np.argmax(q_table[state, :])
    state, reward, terminated, truncated, info = env.step(action)
    total_rewards += reward
    time.sleep(0.5)  # slow down rendering
    if terminated or truncated:
        break

print(f"Total reward in test: {total_rewards}")
env.close()
