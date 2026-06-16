import os
import random
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt


def set_seed(seed=100):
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
    z1 = np.dot(state, params["W1"]) + params["b1"]
    a1 = relu(z1)
    z2 = np.dot(a1, params["W2"]) + params["b2"]
    a2 = relu(z2)
    z3 = np.dot(a2, params["W3"]) + params["b3"]
    return z3


def get_shapes(params):
    return {k: v.shape for k, v in params.items()}


# Damit die Parameter effizient mit Crossover und Mutation bearbeitet werden können
def flatten_params(params):
    flat_list = []
    for value in params.values():
        flat_value = value.flatten()
        flat_list.append(flat_value)

    concatenated_array = np.concatenate(flat_list)
    return concatenated_array


def unflatten_params(flat_array, shapes):
    params = {}
    start_idx = 0

    for key, shape in shapes.items():
        layer_size = np.prod(shape)
        end_idx = start_idx + layer_size

        flat_segment = flat_array[start_idx:end_idx]
        reshaped_segment = flat_segment.reshape(shape)

        params[key] = reshaped_segment
        start_idx = end_idx

    return params


def evaluate_fitness(env, flat_weights, shapes, episodes=3, max_steps=500, base_seed=100):
    params = unflatten_params(flat_weights, shapes)
    total_reward = 0.0

    # Die Cartpole-Umgebung generiert bei jedem Durchlauf einen zufälligen Startzustand.
    # Ein einzelner Testlauf bewertet ein Individuum dementsprechend abhängig von diesem
    # Zufallsstart. Um die Abhängigkeit vom Zufall zu minimieren, lassen wir es mehrmals laufen.
    for ep in range(episodes):
        state, _ = env.reset(seed=base_seed + ep)
        for _ in range(max_steps):
            # Nach Greedy-Strategie wird die beste Aktion gewählt.
            q_values = forward_pass(np.array([state]), params)
            action = np.argmax(q_values[0])
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

    # Fitness der Individuen: Durchschnitt der summierten Belohnungen über alle Episoden.
    # Dies entspricht der Anzahl überlebter Schritte beim Cartpole-Problem. Das Maximieren
    # dieses Wertes spiegelt den Erfolg bei der Aufgabe wider, nämlich den Stab so lange wie
    # möglich oben zu balancieren.
    return total_reward / episodes


def neuroevolution(pop_size=50, generations=30, mutation_rate=0.1, mutation_scale=0.1, top_k=10,
                   selection_method='elitism', seed=100):
    set_seed(seed)
    env = gym.make('CartPole-v1')
    env.action_space.seed(seed)

    dummy_params = init_params()
    shapes = get_shapes(dummy_params)
    param_size = len(flatten_params(dummy_params))

    population = [np.random.randn(param_size) for _ in range(pop_size)]
    best_fitness_history = []

    best_index = population[0]
    for generation in range(generations):
        fitness_scores = [evaluate_fitness(env, ind, shapes, base_seed=seed) for ind in population]

        # Identifikation des besten Individuums für Historie und Elitismus
        best_index = np.argmax(fitness_scores)
        best_fitness = fitness_scores[best_index]
        best_index = population[best_index]
        best_fitness_history.append(best_fitness)

        print(f"Generation {generation + 1}/{generations} | Best Fitness: {best_fitness}")

        if best_fitness >= 500:
            print("Optimaler Fitnesswert erreicht.")
            break

        # Behalte das absolut beste Individuum unverändert
        new_population = [best_index]

        # Die top_k Individuen mit der höchsten Fitness werden deterministisch
        # für die Reproduktion gewählt.
        if selection_method == 'elitism':
            sorted_indices = np.argsort(fitness_scores)[::-1]
            best_individuals = [population[i] for i in sorted_indices[:top_k]]

            while len(new_population) < pop_size:
                # Selektion
                index1, index2 = np.random.choice(top_k, 2, replace=False)
                parent1, parent2 = best_individuals[index1], best_individuals[index2]

                # Uniform Crossover: Bei unserem flachen Weights-Vektor haben die Gewichte
                # keine räumlichen Abhängigkeiten. Uniform Crossover is hierfür geeignet, da
                # hier alle Gewichte unabhängig voneinander behandelt werden und so
                # ohne strukturellen Bias rekombiniert werden kann.
                mask = np.random.rand(param_size) > 0.5
                child = np.where(mask, parent1, parent2)

                # Mutation mit Gaussian Noise
                mutation_mask = np.random.rand(param_size) < mutation_rate
                noise = np.random.randn(param_size) * mutation_scale
                child += mutation_mask * noise

                new_population.append(child)

        # Es werden Individuen stochastisch aus der Population gewählt,
        # welche dann für die Reproduktion benutzt werden. Dabei haben
        # die fitteren Individuen bessere Chancen.
        elif selection_method == 'proportional':
            total_fitness = np.sum(fitness_scores)
            if total_fitness == 0:
                probs = np.ones(pop_size) / pop_size
            else:
                probs = np.array(fitness_scores) / total_fitness

            while len(new_population) < pop_size:
                # Selektion
                parent_indices = np.random.choice(pop_size, 2, p=probs, replace=False)
                parent1, parent2 = population[parent_indices[0]], population[parent_indices[1]]

                # Crossover
                mask = np.random.rand(param_size) > 0.5
                child = np.where(mask, parent1, parent2)

                # Mutation
                mutation_mask = np.random.rand(param_size) < mutation_rate
                noise = np.random.randn(param_size) * mutation_scale
                child += mutation_mask * noise

                new_population.append(child)

        population = new_population

    env.close()

    plt.plot(best_fitness_history)
    plt.xlabel('Generation')
    plt.ylabel('Beste Fitness')
    plt.title(f'Trainingsverlauf ({selection_method})')
    plt.show()

    return best_index, shapes


# Training
best_weights, param_shapes = neuroevolution(selection_method='elitism', seed=100)

# Wir haben mit verschiedenen Seeds beide Selektionsarten ausprobiert.
# Insgesamt kamen wir zum Ergebnis, dass 'elitism' etwas besser beim
# Training abschneidet. Dieses Ergebnis hatten wir ja bereits in der vierten
# Hausaufgabe, deshalb macht es Sinn, dass es hier wieder der Fall ist.
# Der Selektionsdruck ist beim 'elitism' einfach größer, da immer die besten
# Individuen ausgewählt werden. Insgesamt haben wir aber auch festgestellt,
# dass zumindest in dieser Aufgabe der Unterschied vernachlässigbar ist, da
# (wie Marcel in einer E-Mail bereits angeteasert hat) die Neuroevolution
# außerordentlich gut für diese Aufgabe geeignet ist, weshalb die genaue
# Auswahl der Selektionsart nicht so wichtig ist.


def final_test(flat_weights, shapes, tests=100, seed=100):
    env = gym.make('CartPole-v1')
    env.action_space.seed(seed)
    params = unflatten_params(flat_weights, shapes)
    scores = []

    for i in range(tests):
        state, _ = env.reset(seed=seed + i)
        total_reward = 0
        done = False

        while not done:
            # Aktionen werden rein deterministisch basierend auf dem Model gewählt.
            q_values = forward_pass(np.array([state]), params)
            action = np.argmax(q_values[0])
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

        scores.append(total_reward)

    env.close()
    avg_score = np.mean(scores)
    print(f"Durchschnittsscore über {tests} Durchläufe: {avg_score}")
    return avg_score


average_score = final_test(best_weights, param_shapes, seed=100)
