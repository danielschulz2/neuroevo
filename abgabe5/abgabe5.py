# Neuroevo Abgabe 5 von:
# Daniel Schulz 10051391
# Zana Abe 10051375

import os
import numpy as np
import random
from collections import deque
import gymnasium as gym
import matplotlib.pyplot as plt
import copy


def set_seed(seed: int = 167):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def relu(x):
    return np.maximum(0, x)


def init_params(input_size=4, hidden_size=32, output_size=2):
    params = {
        "W1": np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / (input_size + hidden_size)),
        "b1": np.zeros((1, hidden_size)),
        "W2": np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / (hidden_size + hidden_size)),
        "b2": np.zeros((1, hidden_size)),
        "W3": np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / (hidden_size + output_size)),
        "b3": np.zeros((1, output_size))
    }
    return params


def forward_pass(state, params):
    # Hidden Layer 1
    z1 = np.dot(state, params["W1"]) + params["b1"]
    a1 = relu(z1)

    # Hidden Layer 2
    z2 = np.dot(a1, params["W2"]) + params["b2"]
    a2 = relu(z2)

    # Output Layer (Lineare Ausgabe für Q-Werte)
    z3 = np.dot(a2, params["W3"]) + params["b3"]
    q_values = z3

    cache = {"state": state, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "q_values": q_values}
    return q_values, cache


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)


def backward_pass(params, cache, target_q_values, learning_rate=0.001):
    state = cache["state"]
    a1 = cache["a1"]
    a2 = cache["a2"]
    z1 = cache["z1"]
    z2 = cache["z2"]
    q_values = cache["q_values"]
    n_samples = state.shape[0]

    # Gradient des Mean Squared Error Loss
    dz3 = (q_values - target_q_values) / n_samples

    # Layer 3 (Output Layer)
    dW3 = np.dot(a2.T, dz3)
    db3 = np.sum(dz3, axis=0, keepdims=True)

    # Layer 2 (Hidden Layer 2)
    da2 = np.dot(dz3, params["W3"].T)
    dz2 = da2 * (z2 > 0)  # Ableitung ReLU
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Layer 1 (Hidden Layer 1)
    da1 = np.dot(dz2, params["W2"].T)
    dz1 = da1 * (z1 > 0)  # Ableitung ReLU
    dW1 = np.dot(state.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Gradient Clipping zur Stabilisierung des Trainings
    for d in [dW1, db1, dW2, db2, dW3, db3]:
        np.clip(d, -1, 1, out=d)

    # Parameter Update
    params["W1"] -= learning_rate * dW1
    params["b1"] -= learning_rate * db1
    params["W2"] -= learning_rate * dW2
    params["b2"] -= learning_rate * db2
    params["W3"] -= learning_rate * dW3
    params["b3"] -= learning_rate * db3

    return params


def train_agent(episodes=500, batch_size=256, gamma=0.95, target_update_freq=10, seed=167):
    # Setzen der Seeds vor der Initialisierung der Parameter und Umgebung
    set_seed(seed)

    env = gym.make('CartPole-v1')
    env.action_space.seed(seed)  # Seed für env.action_space.sample()

    params = init_params()

    # Initialisierung des Target Networks
    target_params = copy.deepcopy(params)

    buffer = ReplayBuffer()

    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    learning_rate = 0.001

    rewards_per_episode = []

    for episode in range(episodes):
        # Übergabe des Seeds an env.reset() in der ersten Episode
        if episode == 0:
            state, _ = env.reset(seed=seed)
        else:
            state, _ = env.reset()

        total_reward = 0
        done = False

        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                q_values, _ = forward_pass(np.array([state]), params)
                action = np.argmax(q_values[0])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            if len(buffer) >= batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(batch_size)

                current_q_values, cache = forward_pass(states, params)

                # Berechnung der Q-Werte für den nächsten Zustand mit dem Target Network
                next_q_values, _ = forward_pass(next_states, target_params)
                max_next_q_values = np.max(next_q_values, axis=1)

                targets = np.copy(current_q_values)
                for i in range(batch_size):
                    if dones[i]:
                        targets[i, actions[i]] = rewards[i]
                    else:
                        targets[i, actions[i]] = rewards[i] + gamma * max_next_q_values[i]

                params = backward_pass(params, cache, targets, learning_rate)

        # Periodische Synchronisation des Target Networks mit dem Hauptnetzwerk
        if (episode + 1) % target_update_freq == 0:
            target_params = copy.deepcopy(params)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}/{episodes} | Reward: {total_reward} | Epsilon: {epsilon:.3f}")

    env.close()

    plt.plot(rewards_per_episode)
    plt.xlabel('Episode')
    plt.ylabel('Accumulated Reward')
    plt.title('Trainingsverlauf CartPole Q-Learning')
    plt.show()

    return params


trained_params = train_agent(seed=167)
