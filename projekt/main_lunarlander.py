import copy
import concurrent.futures
import os
import statistics
from typing import Iterable, List, Tuple

# Verhindert, dass jeder Worker intern weitere BLAS-Threads startet.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    from .experiment_und_datenerfassung import NEATExperiment
    from .visualisierung import NEATVisualizer
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from experiment_und_datenerfassung import NEATExperiment
    from visualisierung import NEATVisualizer
    from gym_umgebung import EnvironmentEvaluator


ENV_NAME = "LunarLander-v3"
MAX_STEPS = 1000

# Fitness eines Genoms während des Trainings: Mittelwert über dieselben fünf
# Startbedingungen für alle Genome einer Generation.
TRAIN_EPISODES = 5

# Ein Kandidat mit Trainingsfitness >= 200 wird vor einem Abbruch noch einmal
# auf neuen Startbedingungen geprüft.
CONFIRM_EPISODES = 20

# Abschließende unabhängige Bewertung des gewählten Genoms.
ROBUST_EVAL_EPISODES = 50
SOLVED_THRESHOLD = 200.0

# Getrennte Seed-Bereiche vermeiden Überschneidungen zwischen Training,
# Kandidatenprüfung und Abschlussprüfung.
TRAIN_SEED_BASE = 10_000
CONFIRM_SEED_BASE = 1_000_000
ROBUST_SEED_BASE = 2_000_000

# Auf Windows/PyCharm nicht sämtliche Kerne belegen.
MAX_WORKERS = max(1, min(12, (os.cpu_count() or 2) - 1))
CHUNKSIZE = 4

# Jeder Worker besitzt eine wiederverwendete Umgebung.
_worker_evaluator = None


def initialize_worker() -> None:
    global _worker_evaluator
    _worker_evaluator = EnvironmentEvaluator(env_name=ENV_NAME)


def evaluate_genome_worker(args) -> Tuple[int, float]:
    """Bewertet ein Genom über vorgegebene Seeds und liefert den Mittelwert."""
    global _worker_evaluator
    genome, episode_seeds = args

    if _worker_evaluator is None:
        initialize_worker()

    rewards = [
        _worker_evaluator.evaluate_genome(
            genome,
            max_steps=MAX_STEPS,
            seed=seed,
        )
        for seed in episode_seeds
    ]

    return genome.genome_id, statistics.fmean(rewards)


def evaluate_genome_on_seeds(
    genome,
    episode_seeds: Iterable[int],
    env_name: str = ENV_NAME,
    max_steps: int = MAX_STEPS,
) -> List[float]:
    """Bewertet ein einzelnes Genom seriell auf festgelegten Startbedingungen."""
    evaluator = EnvironmentEvaluator(env_name=env_name)
    rewards = []

    try:
        for seed in episode_seeds:
            rewards.append(
                evaluator.evaluate_genome(
                    genome,
                    max_steps=max_steps,
                    seed=seed,
                )
            )
    finally:
        evaluator.close()

    return rewards


def summarize_rewards(rewards: List[float]) -> Tuple[float, float, float, float, float]:
    """Liefert Mittelwert, Minimum, Maximum, Standardabweichung und Erfolgsquote."""
    average = statistics.fmean(rewards)
    minimum = min(rewards)
    maximum = max(rewards)
    std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    solved_rate = sum(reward >= SOLVED_THRESHOLD for reward in rewards) / len(rewards)
    return average, minimum, maximum, std, solved_rate


def make_seeds(start: int, count: int) -> List[int]:
    return list(range(start, start + count))


if __name__ == "__main__":
    POPULATION_SIZE = 200
    MAX_GENERATIONS = 150

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
    )

    # Werte nahe an den Einstellungen des ursprünglichen NEAT-Papers.
    # Die bisherigen Werte delta_t=1.2, add_connection_rate=0.5 und
    # add_node_rate=0.3 erzeugten bei 200 Genomen über 100 Kleinstspezies.
    experiment.pop_manager.c1 = 1.0
    experiment.pop_manager.c2 = 1.0
    experiment.pop_manager.c3 = 0.4
    experiment.pop_manager.delta_t = 0.25
    experiment.pop_manager.survival_rate = 0.5
    experiment.pop_manager.weight_mutation_rate = 0.8
    experiment.pop_manager.add_connection_rate = 0.05
    experiment.pop_manager.add_node_rate = 0.03

    best_training_genome = None
    best_training_fitness = -float("inf")

    best_confirmed_genome = None
    best_confirmed_fitness = -float("inf")
    confirmation_index = 0
    solved_during_training = False

    # Der Prozesspool bleibt für alle Generationen geöffnet.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=initialize_worker,
    ) as executor:
        for generation in range(experiment.max_generations):
            # Alle Genome einer Generation werden auf denselben zufälligen
            # Startbedingungen verglichen. In der nächsten Generation ändern
            # sich die Seeds wieder.
            generation_seed_start = (
                TRAIN_SEED_BASE + generation * TRAIN_EPISODES
            )
            generation_seeds = make_seeds(
                generation_seed_start,
                TRAIN_EPISODES,
            )

            tasks = [
                (genome, generation_seeds)
                for genome in experiment.population
            ]

            results = executor.map(
                evaluate_genome_worker,
                tasks,
                chunksize=CHUNKSIZE,
            )

            fitness_scores = dict(results)

            best_current_genome = max(
                experiment.population,
                key=lambda genome: fitness_scores[genome.genome_id],
            )
            current_max_fitness = fitness_scores[
                best_current_genome.genome_id
            ]

            if current_max_fitness > best_training_fitness:
                best_training_fitness = current_max_fitness
                best_training_genome = copy.deepcopy(best_current_genome)

            # Speziation und Fitness-Sharing.
            experiment.pop_manager.speciate(experiment.population)
            for species in experiment.pop_manager.species:
                for member in species.members:
                    species.fitness_scores[member.genome_id] = (
                        fitness_scores[member.genome_id]
                    )
            experiment.pop_manager.adjust_fitness()

            fitness_values = list(fitness_scores.values())
            sorted_fitness = sorted(fitness_values, reverse=True)
            current_avg_fitness = statistics.fmean(fitness_values)
            current_median_fitness = statistics.median(fitness_values)
            top_10_avg_fitness = statistics.fmean(sorted_fitness[:10])

            active_conns = sum(
                connection.enabled
                for connection in best_current_genome.connections.values()
            )

            experiment.history["max_fitness"].append(current_max_fitness)
            experiment.history["avg_fitness"].append(current_avg_fitness)
            experiment.history["num_species"].append(
                len(experiment.pop_manager.species)
            )
            experiment.history["best_genome_nodes"].append(
                len(best_current_genome.nodes)
            )
            experiment.history["best_genome_conns"].append(active_conns)

            print(
                f"Gen {generation}: "
                f"Best Genome Avg ({TRAIN_EPISODES} Ep.) = "
                f"{current_max_fitness:.2f}, "
                f"Population Avg = {current_avg_fitness:.2f}, "
                f"Median = {current_median_fitness:.2f}, "
                f"Top-10 Avg = {top_10_avg_fitness:.2f}, "
                f"Species = {len(experiment.pop_manager.species)}, "
                f"delta_t = {experiment.pop_manager.delta_t:.2f}"
            )

            # Ein hoher Trainingswert ist nur ein Kandidat. Abgebrochen wird
            # erst, wenn das Genom auch auf 20 frischen Episoden überzeugt.
            if current_max_fitness >= SOLVED_THRESHOLD:
                confirm_seed_start = (
                    CONFIRM_SEED_BASE
                    + confirmation_index * CONFIRM_EPISODES
                )
                confirmation_index += 1
                confirm_seeds = make_seeds(
                    confirm_seed_start,
                    CONFIRM_EPISODES,
                )

                confirm_rewards = evaluate_genome_on_seeds(
                    best_current_genome,
                    confirm_seeds,
                )
                (
                    confirm_avg,
                    confirm_min,
                    confirm_max,
                    confirm_std,
                    confirm_solved_rate,
                ) = summarize_rewards(confirm_rewards)

                print(
                    f"  Kandidatenprüfung ({CONFIRM_EPISODES} frische Episoden): "
                    f"Avg = {confirm_avg:.2f}, "
                    f"Std = {confirm_std:.2f}, "
                    f"Min = {confirm_min:.2f}, "
                    f"Max = {confirm_max:.2f}, "
                    f"Anteil >= 200 = {confirm_solved_rate:.0%}"
                )

                if confirm_avg > best_confirmed_fitness:
                    best_confirmed_fitness = confirm_avg
                    best_confirmed_genome = copy.deepcopy(
                        best_current_genome
                    )

                if confirm_avg >= SOLVED_THRESHOLD:
                    solved_during_training = True
                    print(
                        "  Kandidat bestätigt. Training wird beendet."
                    )
                    break

                print(
                    "  Kandidat nicht bestätigt. Evolution wird fortgesetzt."
                )

            if generation < experiment.max_generations - 1:
                experiment.population = experiment.pop_manager.reproduce(
                    experiment.innovation_tracker,
                    global_elite=best_current_genome,
                )

    experiment.evaluator.close()

    # Ein bestätigtes Genom wird bevorzugt. Falls nie ein Kandidat bestätigt
    # wurde, wird das beste Trainingsgenom abschließend trotzdem robust geprüft.
    final_genome = best_confirmed_genome or best_training_genome

    if final_genome is not None:
        robust_seeds = make_seeds(
            ROBUST_SEED_BASE,
            ROBUST_EVAL_EPISODES,
        )
        robust_rewards = evaluate_genome_on_seeds(
            final_genome,
            robust_seeds,
        )
        (
            robust_avg,
            robust_min,
            robust_max,
            robust_std,
            robust_solved_rate,
        ) = summarize_rewards(robust_rewards)

        print(
            f"\nAbschließende robuste Evaluation "
            f"({ROBUST_EVAL_EPISODES} frische Episoden):\n"
            f"Avg Fit = {robust_avg:.2f}, "
            f"Std = {robust_std:.2f}, "
            f"Min Fit = {robust_min:.2f}, "
            f"Max Fit = {robust_max:.2f}, "
            f"Anteil >= 200 = {robust_solved_rate:.0%}"
        )

        print(
            f"Bester Trainingsmittelwert: "
            f"{best_training_fitness:.2f} über {TRAIN_EPISODES} Episoden."
        )

        if robust_avg >= SOLVED_THRESHOLD:
            print(
                "LunarLander robust gelöst: "
                "Der Durchschnitt über 50 Episoden liegt bei mindestens 200."
            )
        else:
            print(
                "LunarLander noch nicht robust gelöst: "
                "Einzelne gute Landungen reichen für den Abbruch nicht aus."
            )

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)

    # Zusaetzliche Visualisierungen fuer die Abschlussauswertung.
    # Die bisherigen Plots bleiben unveraendert erhalten.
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

    if final_genome is not None:
        title_suffix = (
            "bestätigtes Genom"
            if best_confirmed_genome is not None
            else "bestes Trainingsgenom"
        )
        visualizer.plot_genome(
            final_genome,
            title=f"Topologie: {title_suffix} - {ENV_NAME}",
        )