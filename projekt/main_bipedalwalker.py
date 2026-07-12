import os

# Verhindert, dass jeder Worker intern noch weitere NumPy-/BLAS-Threads startet.
# Muss möglichst früh gesetzt werden.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import concurrent.futures

try:
    from .experiment_und_datenerfassung import *
    from .visualisierung import *
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from experiment_und_datenerfassung import *
    from visualisierung import *
    from gym_umgebung import EnvironmentEvaluator


BIPEDAL_ENV_NAME = "BipedalWalker-v3"

# Schnelle Trainingsevaluation
BIPEDAL_TRAIN_EPISODES = 1

# Nur vielversprechende Kandidaten werden genauer geprüft
BIPEDAL_CONFIRM_EPISODES = 5

# Abschließende robuste Evaluation
BIPEDAL_ROBUST_EVAL_EPISODES = 30

BIPEDAL_MAX_STEPS = 1600

# Nicht mehr Worker als vorhandene logische Kerne verwenden.
# Ein Kern bleibt für Windows und PyCharm frei.
BIPEDAL_MAX_WORKERS = max(
    1,
    min(12, (os.cpu_count() or 2) - 1)
)

# Kleine Chunks reduzieren Kommunikationsaufwand,
# ohne die Worker zu ungleichmäßig auszulasten.
BIPEDAL_CHUNKSIZE = 3


# Jeder Worker-Prozess besitzt eine eigene, wiederverwendete Umgebung.
_worker_evaluator = None


def initialize_worker():
    global _worker_evaluator

    _worker_evaluator = EnvironmentEvaluator(
        env_name=BIPEDAL_ENV_NAME
    )


def evaluate_genome_worker(args):
    global _worker_evaluator

    genome, episodes = args

    if _worker_evaluator is None:
        initialize_worker()

    total_fitness = 0.0

    for _ in range(episodes):
        total_fitness += _worker_evaluator.evaluate_genome(
            genome,
            max_steps=BIPEDAL_MAX_STEPS
        )

    average_fitness = total_fitness / episodes

    return genome.genome_id, average_fitness


def evaluate_best_genome_robustly(
    genome,
    episodes=BIPEDAL_ROBUST_EVAL_EPISODES
):
    evaluator = EnvironmentEvaluator(
        env_name=BIPEDAL_ENV_NAME
    )

    rewards = []

    try:
        for _ in range(episodes):
            reward = evaluator.evaluate_genome(
                genome,
                max_steps=BIPEDAL_MAX_STEPS
            )
            rewards.append(reward)
    finally:
        evaluator.close()

    avg_reward = sum(rewards) / len(rewards)

    return avg_reward, min(rewards), max(rewards)


def summarize_population_topology(population):
    node_counts = [
        len(genome.nodes)
        for genome in population
    ]

    active_conn_counts = [
        sum(
            1
            for connection in genome.connections.values()
            if connection.enabled
        )
        for genome in population
    ]

    hidden_genomes = sum(
        1
        for genome in population
        if any(
            node.node_type.name == "HIDDEN"
            for node in genome.nodes.values()
        )
    )

    return {
        "avg_nodes": sum(node_counts) / len(node_counts),
        "max_nodes": max(node_counts),
        "avg_conns": sum(active_conn_counts) / len(active_conn_counts),
        "max_conns": max(active_conn_counts),
        "hidden_genomes": hidden_genomes,
    }


if __name__ == "__main__":
    ENV_NAME = BIPEDAL_ENV_NAME

    # Schneller als 300 Genome.
    # Falls die Ergebnisse zu instabil werden, auf 200 erhöhen.
    POPULATION_SIZE = 150
    MAX_GENERATIONS = 300

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    experiment.pop_manager.delta_t = 2
    experiment.pop_manager.survival_rate = 0.3
    experiment.pop_manager.add_connection_rate = 0.25
    experiment.pop_manager.add_node_rate = 0.10

    best_genome_overall = None
    max_fitness_overall = -float("inf")

    # Der Executor wird nur einmal erzeugt und bleibt für alle
    # Generationen geöffnet.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=BIPEDAL_MAX_WORKERS,
        initializer=initialize_worker
    ) as executor:

        for generation in range(experiment.max_generations):
            fitness_scores = {}

            tasks = [
                (genome, BIPEDAL_TRAIN_EPISODES)
                for genome in experiment.population
            ]

            results = executor.map(
                evaluate_genome_worker,
                tasks,
                chunksize=BIPEDAL_CHUNKSIZE
            )

            for genome_id, fitness in results:
                fitness_scores[genome_id] = fitness

            current_max_fitness = max(fitness_scores.values())
            current_avg_fitness = (
                sum(fitness_scores.values()) / experiment.pop_size
            )

            best_current_genome = max(
                experiment.population,
                key=lambda genome: fitness_scores[genome.genome_id]
            )

            # Neues global bestes Genom speichern
            if current_max_fitness > max_fitness_overall:
                max_fitness_overall = current_max_fitness
                best_genome_overall = copy.deepcopy(
                    best_current_genome
                )

            # Speziation
            experiment.pop_manager.speciate(
                experiment.population
            )

            for species in experiment.pop_manager.species:
                for member in species.members:
                    species.fitness_scores[member.genome_id] = (
                        fitness_scores[member.genome_id]
                    )

            # Fitness-Sharing
            experiment.pop_manager.adjust_fitness()

            topology = summarize_population_topology(
                experiment.population
            )

            active_conns = sum(
                1
                for connection
                in best_current_genome.connections.values()
                if connection.enabled
            )

            experiment.history["max_fitness"].append(
                current_max_fitness
            )
            experiment.history["avg_fitness"].append(
                current_avg_fitness
            )
            experiment.history["num_species"].append(
                len(experiment.pop_manager.species)
            )
            experiment.history["best_genome_nodes"].append(
                len(best_current_genome.nodes)
            )
            experiment.history["best_genome_conns"].append(
                active_conns
            )

            print(
                f"Gen {generation}: "
                f"Max Fit = {current_max_fitness:.2f}, "
                f"Avg Fit = {current_avg_fitness:.2f}, "
                f"Species = {len(experiment.pop_manager.species)}, "
                f"Nodes = {len(best_current_genome.nodes)}, "
                f"Conns = {active_conns}, "
                f"Pop Max Nodes = {topology['max_nodes']}, "
                f"Pop Max Conns = {topology['max_conns']}, "
                f"Hidden Genomes = {topology['hidden_genomes']}"
            )

            # Da das Training nur eine Episode nutzt, wird ein Kandidat
            # mit Fitness >= 300 noch einmal genauer geprüft.
            if current_max_fitness >= 300.0:
                _, confirmed_fitness = evaluate_genome_worker(
                    (
                        best_current_genome,
                        BIPEDAL_CONFIRM_EPISODES
                    )
                )

                print(
                    f"Bestätigung über "
                    f"{BIPEDAL_CONFIRM_EPISODES} Episoden: "
                    f"{confirmed_fitness:.2f}"
                )

                if confirmed_fitness >= 300.0:
                    best_genome_overall = copy.deepcopy(
                        best_current_genome
                    )
                    max_fitness_overall = confirmed_fitness
                    break

            if generation < experiment.max_generations - 1:
                experiment.population = (
                    experiment.pop_manager.reproduce(
                        experiment.innovation_tracker,
                        global_elite=best_current_genome
                    )
                )

    experiment.evaluator.close()

    if best_genome_overall is not None:
        robust_avg, robust_min, robust_max = (
            evaluate_best_genome_robustly(
                best_genome_overall
            )
        )

        print(
            f"Robuste Nachevaluation über "
            f"{BIPEDAL_ROBUST_EVAL_EPISODES} Episoden: "
            f"Avg Fit = {robust_avg:.2f}, "
            f"Min Fit = {robust_min:.2f}, "
            f"Max Fit = {robust_max:.2f}"
        )

        if robust_avg >= 300.0:
            print(
                "BipedalWalker robust gelöst: "
                "Durchschnitt liegt über 300.0."
            )
        else:
            print(
                "BipedalWalker verbessert, aber die robuste "
                "Durchschnittsfitness liegt noch unter 300.0."
            )

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)

    if best_genome_overall is not None:
        visualizer.plot_genome(
            best_genome_overall,
            title=f"Topologie des besten Genoms - {ENV_NAME}"
        )
    # Zusaetzliche Visualisierungen fuer die Abschlussauswertung.
    # Die bisherigen Fitness-, Komplexitaets- und Best-Genom-Plots bleiben bestehen.
    visualizer.plot_species_fitness_distribution(
        experiment.pop_manager.species,
        max_species=20,
    )
    visualizer.plot_species_champions(
        experiment.pop_manager.species,
        max_species=6,
    )
    visualizer.plot_successful_and_unsuccessful_networks(
        experiment.pop_manager.species,
        examples_per_group=3,
    )
    visualizer.plot_genetic_distance_matrix(
        experiment.pop_manager.species,
        experiment.pop_manager,
        max_species=15,
    )
    visualizer.plot_genetic_distance_distribution(
        experiment.population,
        experiment.pop_manager,
        max_pairs=1500,
    )