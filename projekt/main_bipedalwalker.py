import os

# Verhindert, dass jeder Worker intern noch weitere NumPy-/BLAS-Threads startet.
# Muss möglichst früh gesetzt werden.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import copy
import math
import random
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    from .datenstrukturen_genotyp import Genome
    from .experiment_und_datenerfassung import NEATExperiment
    from .visualisierung import NEATVisualizer
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from datenstrukturen_genotyp import Genome
    from experiment_und_datenerfassung import NEATExperiment
    from visualisierung import NEATVisualizer
    from gym_umgebung import EnvironmentEvaluator


BIPEDAL_ENV_NAME = "BipedalWalker-v3"
BIPEDAL_MAX_STEPS = 1600

# Überarbeitung von Zanas stand: Alle Genome einer Generation sehen exakt
# dieselben Anchor- und Rotations-Seeds. Damit hängt das Ranking nicht mehr von
# Worker-Zuteilung oder einem zufällig leichten Terrain ab.
BIPEDAL_TRAIN_ANCHOR_SEEDS = (10_000, 10_001)
BIPEDAL_TRAIN_ROTATING_SEED_BASE = 100_000
BIPEDAL_TRAIN_EPISODES = len(BIPEDAL_TRAIN_ANCHOR_SEEDS) + 1

# Die Top-K werden auf frischen, generationsspezifischen Seeds nachgeprüft. Das
# Screening beeinflusst nur den unmutierten Generation-Eliten, nicht die
# Fitnesswerte der restlichen Population.
BIPEDAL_SCREEN_TOP_K = 8
BIPEDAL_SCREEN_EPISODES = 3
BIPEDAL_SCREEN_SEED_BASE = 1_000_000

# Validation bleibt von Elternwahl und Speziesbudget getrennt. Nur sie bestimmt
# die externe Hall of Fame und damit den Kandidaten für den einmaligen Testlauf.
BIPEDAL_VALIDATION_INTERVAL = 10
BIPEDAL_VALIDATION_CANDIDATES = 3
BIPEDAL_VALIDATION_EPISODES = 10
BIPEDAL_VALIDATION_SEEDS = tuple(
    range(2_000_000, 2_000_000 + BIPEDAL_VALIDATION_EPISODES)
)

BIPEDAL_CONFIRM_EPISODES = 20
BIPEDAL_CONFIRM_SEEDS = tuple(
    range(3_000_000, 3_000_000 + BIPEDAL_CONFIRM_EPISODES)
)
BIPEDAL_ROBUST_EVAL_EPISODES = 30
BIPEDAL_TEST_SEEDS = tuple(
    range(4_000_000, 4_000_000 + BIPEDAL_ROBUST_EVAL_EPISODES)
)

BIPEDAL_SOLVED_THRESHOLD = 300.0
BIPEDAL_ARCHIVE_SIZE = 5
BIPEDAL_ACTIVE_GLOBAL_ELITES = 2
BIPEDAL_MASTER_SEED = 20_260_712
BIPEDAL_STRUCTURE_WARMUP_GENERATIONS = 30
BIPEDAL_ADD_CONNECTION_RATE = 0.03
BIPEDAL_ADD_NODE_RATE = 0.008

# Fan-in 25: 1/sqrt(25)=0.2 verhindert gesättigte Startaktionen.
BIPEDAL_INITIAL_WEIGHT_SCALE = 1.0 / math.sqrt(25.0)

# Nicht mehr Worker als vorhandene logische Kerne verwenden.
# Ein Kern bleibt für Windows und PyCharm frei.
BIPEDAL_MAX_WORKERS = max(
    1,
    min(12, (os.cpu_count() or 2) - 1),
)
BIPEDAL_CHUNKSIZE = 3


# Jeder Worker-Prozess besitzt eine eigene, wiederverwendete Umgebung.
_worker_evaluator = None


@dataclass
class EliteRecord:
    genome: Genome
    score: float
    minimum: float
    standard_deviation: float
    generation: int
    source: str


def initialize_worker() -> None:
    global _worker_evaluator
    _worker_evaluator = EnvironmentEvaluator(env_name=BIPEDAL_ENV_NAME)


def evaluate_genome_worker(args) -> Tuple[int, Tuple[float, ...]]:
    """Bewertet ein Genom reproduzierbar auf einer vorgegebenen Seed-Suite."""
    global _worker_evaluator
    genome, episode_seeds = args

    if _worker_evaluator is None:
        initialize_worker()

    rewards = tuple(
        _worker_evaluator.evaluate_genome(
            genome,
            max_steps=BIPEDAL_MAX_STEPS,
            seed=seed,
        )
        for seed in episode_seeds
    )
    return genome.genome_id, rewards


def evaluate_batch(
    executor,
    genomes: Sequence[Genome],
    episode_seeds: Iterable[int],
    chunksize: int = BIPEDAL_CHUNKSIZE,
) -> Dict[int, Tuple[float, ...]]:
    """Evaluiert jedes Genom auf derselben Seed-Suite."""
    seed_tuple = tuple(episode_seeds)
    if not seed_tuple:
        raise ValueError("Mindestens ein Evaluations-Seed ist erforderlich.")

    genome_ids = [genome.genome_id for genome in genomes]
    if len(genome_ids) != len(set(genome_ids)):
        raise ValueError("evaluate_batch erwartet eindeutige genome_ids.")

    tasks = [(genome, seed_tuple) for genome in genomes]
    results = executor.map(
        evaluate_genome_worker,
        tasks,
        chunksize=chunksize,
    )
    return dict(results)


def reward_summary(rewards: Sequence[float]) -> Tuple[float, float, float]:
    if not rewards:
        raise ValueError("Eine leere Reward-Liste kann nicht ausgewertet werden.")
    average = statistics.fmean(rewards)
    minimum = min(rewards)
    std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    return average, minimum, std


def genome_signature(genome: Genome):
    """Stabile Signatur ohne genome_id zur Deduplizierung von Eliten."""
    nodes = tuple(sorted(
        (node.node_id, node.node_type.name)
        for node in genome.nodes.values()
    ))
    connections = tuple(sorted(
        (
            conn.innovation_num,
            conn.in_node,
            conn.out_node,
            conn.weight,
            conn.enabled,
        )
        for conn in genome.connections.values()
    ))
    return nodes, connections


def select_unique_genomes(
    candidates: Iterable[Genome],
    limit: int,
) -> List[Genome]:
    """Wählt bis zu ``limit`` bitverschiedene Genome in Prioritätsreihenfolge."""
    selected = []
    seen = set()
    for genome in candidates:
        signature = genome_signature(genome)
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(genome)
        if len(selected) == limit:
            break
    return selected


def update_archive(
    archive: List[EliteRecord],
    candidates: Iterable[EliteRecord],
    max_size: int = BIPEDAL_ARCHIVE_SIZE,
) -> List[EliteRecord]:
    """Aktualisiert eine deduplizierte, unveränderliche Top-K-Hall-of-Fame."""
    best_by_signature = {
        genome_signature(record.genome): copy.deepcopy(record)
        for record in archive
    }

    for candidate in candidates:
        signature = genome_signature(candidate.genome)
        previous = best_by_signature.get(signature)
        candidate_key = (
            candidate.score,
            candidate.minimum,
            -candidate.standard_deviation,
        )
        previous_key = (
            previous.score,
            previous.minimum,
            -previous.standard_deviation,
        ) if previous is not None else None

        if previous_key is None or candidate_key > previous_key:
            best_by_signature[signature] = copy.deepcopy(candidate)

    ranked = sorted(
        best_by_signature.values(),
        key=lambda record: (
            -record.score,
            -record.minimum,
            record.standard_deviation,
            record.generation,
        ),
    )
    return ranked[:max_size]


def make_screen_seeds(generation: int) -> Tuple[int, ...]:
    start = (
        BIPEDAL_SCREEN_SEED_BASE
        + generation * BIPEDAL_SCREEN_EPISODES
    )
    return tuple(range(start, start + BIPEDAL_SCREEN_EPISODES))


def evaluate_genome_on_seeds(
    genome: Genome,
    episode_seeds: Iterable[int],
) -> List[float]:
    """Serielle Evaluation außerhalb des langlebigen Trainings-Pools."""
    evaluator = EnvironmentEvaluator(env_name=BIPEDAL_ENV_NAME)
    rewards = []
    try:
        for seed in episode_seeds:
            rewards.append(
                evaluator.evaluate_genome(
                    genome,
                    max_steps=BIPEDAL_MAX_STEPS,
                    seed=seed,
                )
            )
    finally:
        evaluator.close()
    return rewards


def summarize_population_topology(population: Sequence[Genome]):
    node_counts = [len(genome.nodes) for genome in population]
    active_conn_counts = [
        sum(connection.enabled for connection in genome.connections.values())
        for genome in population
    ]
    total_conn_counts = [
        len(genome.connections)
        for genome in population
    ]
    hidden_genomes = sum(
        any(
            node.node_type.name == "HIDDEN"
            for node in genome.nodes.values()
        )
        for genome in population
    )

    return {
        "avg_nodes": statistics.fmean(node_counts),
        "max_nodes": max(node_counts),
        "avg_active_conns": statistics.fmean(active_conn_counts),
        "max_active_conns": max(active_conn_counts),
        "avg_total_conns": statistics.fmean(total_conn_counts),
        "max_total_conns": max(total_conn_counts),
        "hidden_genomes": hidden_genomes,
        "hidden_fraction": hidden_genomes / len(population),
    }


def records_for_genomes(
    genomes: Sequence[Genome],
    rewards_by_id: Dict[int, Sequence[float]],
    generation: int,
    source: str,
) -> List[EliteRecord]:
    records = []
    for genome in genomes:
        average, minimum, std = reward_summary(
            rewards_by_id[genome.genome_id]
        )
        records.append(
            EliteRecord(
                genome=copy.deepcopy(genome),
                score=average,
                minimum=minimum,
                standard_deviation=std,
                generation=generation,
                source=source,
            )
        )
    return records


if __name__ == "__main__":
    random.seed(BIPEDAL_MASTER_SEED)
    np.random.seed(BIPEDAL_MASTER_SEED)

    ENV_NAME = BIPEDAL_ENV_NAME
    POPULATION_SIZE = 150
    MAX_GENERATIONS = 300

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        initial_weight_scale=BIPEDAL_INITIAL_WEIGHT_SCALE,
    )

    # Überarbeitung von Zanas stand: Diese Raten priorisieren zunächst die
    # Feinoptimierung des dichten 29/100-Ausgangsnetzes. Struktur wächst danach
    # langsam und pro Kind höchstens einmal.
    experiment.pop_manager.c1 = 3.0
    experiment.pop_manager.c2 = 3.0
    experiment.pop_manager.c3 = 0.4
    experiment.pop_manager.delta_t = 0.30
    experiment.pop_manager.target_species_count = 10
    experiment.pop_manager.compatibility_adjustment_rate = 0.02
    experiment.pop_manager.survival_rate = 0.25
    experiment.pop_manager.weight_mutation_rate = 0.90
    experiment.pop_manager.connection_weight_mutation_rate = 0.10
    experiment.pop_manager.weight_perturb_sigma = 0.08
    experiment.pop_manager.weight_reset_rate = 0.02
    experiment.pop_manager.weight_reset_scale = BIPEDAL_INITIAL_WEIGHT_SCALE
    experiment.pop_manager.weight_limit = 3.0
    experiment.pop_manager.add_connection_rate = 0.0
    experiment.pop_manager.add_node_rate = 0.0
    experiment.pop_manager.reenable_connection_rate = 0.01
    experiment.pop_manager.new_connection_weight_scale = (
        BIPEDAL_INITIAL_WEIGHT_SCALE
    )
    experiment.pop_manager.max_stagnation = 30
    experiment.pop_manager.protected_species_count = 2
    experiment.pop_manager.species_elitism = 1
    experiment.pop_manager.minimum_species_offspring = 1

    anchor_archive: List[EliteRecord] = []
    pending_screen_archive: List[EliteRecord] = []
    validation_archive: List[EliteRecord] = []
    validation_cache = {}
    confirmation_cache = {}
    solved_during_training = False

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=BIPEDAL_MAX_WORKERS,
        initializer=initialize_worker,
    ) as executor:
        for generation in range(experiment.max_generations):
            rotating_seed = BIPEDAL_TRAIN_ROTATING_SEED_BASE + generation
            training_seeds = (
                *BIPEDAL_TRAIN_ANCHOR_SEEDS,
                rotating_seed,
            )

            rewards_by_id = evaluate_batch(
                executor,
                experiment.population,
                training_seeds,
            )
            fitness_scores = {
                genome_id: statistics.fmean(rewards)
                for genome_id, rewards in rewards_by_id.items()
            }
            anchor_scores = {
                genome_id: statistics.fmean(
                    rewards[:len(BIPEDAL_TRAIN_ANCHOR_SEEDS)]
                )
                for genome_id, rewards in rewards_by_id.items()
            }

            ranked_population = sorted(
                experiment.population,
                key=lambda genome: fitness_scores[genome.genome_id],
                reverse=True,
            )
            best_current_genome = ranked_population[0]

            screen_candidates = ranked_population[
                :min(BIPEDAL_SCREEN_TOP_K, len(ranked_population))
            ]
            screen_rewards = evaluate_batch(
                executor,
                screen_candidates,
                make_screen_seeds(generation),
                chunksize=1,
            )
            screen_records = records_for_genomes(
                screen_candidates,
                screen_rewards,
                generation,
                source="screen",
            )
            screened_champion = max(
                screen_records,
                key=lambda record: (
                    record.score,
                    record.minimum,
                    -record.standard_deviation,
                ),
            )
            # Gute Screen-Kandidaten zwischen zwei Validation-Terminen dürfen
            # nicht verschwinden, nur weil sie am zehnten Termin nicht erneut
            # aktueller Champion sind.
            pending_screen_archive = update_archive(
                pending_screen_archive,
                screen_records,
                max_size=max(3, BIPEDAL_VALIDATION_CANDIDATES * 2),
            )

            # Der Anchor-Teil ist generationsübergreifend vergleichbar und bildet
            # daher das aktive historische Elite-Archiv. Der rotierende Seed bleibt
            # trotzdem Bestandteil der normalen Selektionsfitness.
            anchor_ranked = sorted(
                experiment.population,
                key=lambda genome: anchor_scores[genome.genome_id],
                reverse=True,
            )[:BIPEDAL_ARCHIVE_SIZE]
            anchor_rewards = {
                genome.genome_id: rewards_by_id[genome.genome_id][
                    :len(BIPEDAL_TRAIN_ANCHOR_SEEDS)
                ]
                for genome in anchor_ranked
            }
            anchor_archive = update_archive(
                anchor_archive,
                records_for_genomes(
                    anchor_ranked,
                    anchor_rewards,
                    generation,
                    source="anchor",
                ),
            )

            validation_mean = float("nan")
            validation_std = float("nan")
            validation_min = float("nan")

            validation_due = (
                generation % BIPEDAL_VALIDATION_INTERVAL == 0
                or generation == experiment.max_generations - 1
            )
            if validation_due:
                candidates_by_signature = {}
                # Reihenfolge: aktueller Train-Champion für die Winner's-Curse-
                # Diagnose, bester noch offener Screen-Kandidat und historischer
                # Anchor-Champion. Danach werden ggf. weitere Pending-Kandidaten
                # aufgefüllt.
                candidate_priority = [best_current_genome]
                if pending_screen_archive:
                    candidate_priority.append(
                        pending_screen_archive[0].genome
                    )
                if anchor_archive:
                    candidate_priority.append(anchor_archive[0].genome)
                candidate_priority.extend(
                    record.genome
                    for record in pending_screen_archive[1:]
                )

                for genome in candidate_priority:
                    candidates_by_signature.setdefault(
                        genome_signature(genome),
                        genome,
                    )
                validation_candidates = list(
                    candidates_by_signature.values()
                )[:BIPEDAL_VALIDATION_CANDIDATES]

                validation_records = []
                unseen_candidates = []
                for genome in validation_candidates:
                    cached_record = validation_cache.get(
                        genome_signature(genome)
                    )
                    if cached_record is None:
                        unseen_candidates.append(genome)
                    else:
                        validation_records.append(
                            copy.deepcopy(cached_record)
                        )

                if unseen_candidates:
                    validation_rewards = evaluate_batch(
                        executor,
                        unseen_candidates,
                        BIPEDAL_VALIDATION_SEEDS,
                        chunksize=1,
                    )
                    new_validation_records = records_for_genomes(
                        unseen_candidates,
                        validation_rewards,
                        generation,
                        source="validation",
                    )
                    for record in new_validation_records:
                        validation_cache[
                            genome_signature(record.genome)
                        ] = copy.deepcopy(record)
                    validation_records.extend(new_validation_records)

                validation_archive = update_archive(
                    validation_archive,
                    validation_records,
                )
                pending_screen_archive = []

                # Überarbeitung von Zanas stand: validation_mean beschreibt
                # bewusst den rohen Train-Champion. So ist der Abstand zwischen
                # Train Max und Validation kein Vergleich zweier verschiedener Netze.
                train_champion_signature = genome_signature(
                    best_current_genome
                )
                validated_train_champion = next(
                    record
                    for record in validation_records
                    if genome_signature(record.genome)
                    == train_champion_signature
                )
                validation_mean = validated_train_champion.score
                validation_std = (
                    validated_train_champion.standard_deviation
                )
                validation_min = validated_train_champion.minimum

            experiment.pop_manager.speciate(experiment.population)
            for species in experiment.pop_manager.species:
                for member in species.members:
                    species.fitness_scores[member.genome_id] = (
                        fitness_scores[member.genome_id]
                    )
            experiment.pop_manager.adjust_fitness()

            fitness_values = list(fitness_scores.values())
            sorted_fitness = sorted(fitness_values, reverse=True)
            current_max_fitness = sorted_fitness[0]
            current_avg_fitness = statistics.fmean(fitness_values)
            current_median_fitness = statistics.median(fitness_values)
            anchor_population_avg = statistics.fmean(
                anchor_scores.values()
            )
            rotating_population_avg = statistics.fmean(
                rewards[-1]
                for rewards in rewards_by_id.values()
            )
            top_count = min(10, len(sorted_fitness))
            top_10_avg_fitness = statistics.fmean(
                sorted_fitness[:top_count]
            )
            topology = summarize_population_topology(experiment.population)
            active_conns = sum(
                connection.enabled
                for connection in best_current_genome.connections.values()
            )

            experiment.history["max_fitness"].append(current_max_fitness)
            experiment.history["avg_fitness"].append(current_avg_fitness)
            experiment.history["median_fitness"].append(
                current_median_fitness
            )
            experiment.history["top10_avg_fitness"].append(
                top_10_avg_fitness
            )
            experiment.history["num_species"].append(
                len(experiment.pop_manager.species)
            )
            experiment.history["best_genome_nodes"].append(
                len(best_current_genome.nodes)
            )
            experiment.history["best_genome_conns"].append(active_conns)
            experiment.history["validation_mean"].append(validation_mean)
            experiment.history["validation_std"].append(validation_std)
            experiment.history["validation_min"].append(validation_min)
            experiment.history["validation_best_so_far"].append(
                validation_archive[0].score
                if validation_archive
                else float("nan")
            )
            experiment.history["anchor_avg_fitness"].append(
                anchor_population_avg
            )
            experiment.history["rotating_avg_fitness"].append(
                rotating_population_avg
            )
            experiment.history["screen_champion_fitness"].append(
                screened_champion.score
            )
            experiment.history["screen_champion_min"].append(
                screened_champion.minimum
            )
            experiment.history["screen_champion_std"].append(
                screened_champion.standard_deviation
            )
            experiment.history["population_avg_nodes"].append(
                topology["avg_nodes"]
            )
            experiment.history["population_max_nodes"].append(
                topology["max_nodes"]
            )
            experiment.history["population_avg_active_conns"].append(
                topology["avg_active_conns"]
            )
            experiment.history["population_max_active_conns"].append(
                topology["max_active_conns"]
            )
            experiment.history["population_avg_total_conns"].append(
                topology["avg_total_conns"]
            )
            experiment.history["population_max_total_conns"].append(
                topology["max_total_conns"]
            )
            experiment.history["hidden_genome_fraction"].append(
                topology["hidden_fraction"]
            )

            print(
                f"Gen {generation:03d}: "
                f"Train({BIPEDAL_TRAIN_EPISODES} Ep.) Max = "
                f"{current_max_fitness:.2f}, "
                f"Top-10 = {top_10_avg_fitness:.2f}, "
                f"Median = {current_median_fitness:.2f}, "
                f"Avg = {current_avg_fitness:.2f}, "
                f"Anchor Avg = {anchor_population_avg:.2f}, "
                f"Rotate Avg = {rotating_population_avg:.2f}, "
                f"Screen Current = {screened_champion.score:.2f}"
                f"+/-{screened_champion.standard_deviation:.2f} "
                f"(Min {screened_champion.minimum:.2f}), "
                f"Species = {len(experiment.pop_manager.species)}, "
                f"delta_t = {experiment.pop_manager.delta_t:.2f}, "
                f"TrainBestTopo = "
                f"{len(best_current_genome.nodes)}N/{active_conns}A, "
                f"Pop Avg = {topology['avg_nodes']:.1f}N/"
                f"{topology['avg_active_conns']:.1f}A/"
                f"{topology['avg_total_conns']:.1f}T, "
                f"Hidden = {topology['hidden_fraction']:.0%}"
            )

            if not math.isnan(validation_mean):
                print(
                    f"  Train-Champion Validation: Mean = "
                    f"{validation_mean:.2f}, "
                    f"Std = {validation_std:.2f}, "
                    f"Min = {validation_min:.2f}, "
                    f"Validation-HOF Best = "
                    f"{validation_archive[0].score:.2f}"
                )

                if validation_archive[0].score >= BIPEDAL_SOLVED_THRESHOLD:
                    confirmation_signature = genome_signature(
                        validation_archive[0].genome
                    )
                    confirmation_mean = confirmation_cache.get(
                        confirmation_signature
                    )
                    if confirmation_mean is None:
                        confirmation_rewards = evaluate_genome_on_seeds(
                            validation_archive[0].genome,
                            BIPEDAL_CONFIRM_SEEDS,
                        )
                        confirmation_mean = statistics.fmean(
                            confirmation_rewards
                        )
                        confirmation_cache[
                            confirmation_signature
                        ] = confirmation_mean
                    print(
                        f"  Bestätigung über "
                        f"{BIPEDAL_CONFIRM_EPISODES} neue Episoden: "
                        f"{confirmation_mean:.2f}"
                    )
                    if confirmation_mean >= BIPEDAL_SOLVED_THRESHOLD:
                        solved_during_training = True
                        break

            if generation < experiment.max_generations - 1:
                structure_search_enabled = (
                    generation + 1 >= BIPEDAL_STRUCTURE_WARMUP_GENERATIONS
                )
                experiment.pop_manager.add_connection_rate = (
                    BIPEDAL_ADD_CONNECTION_RATE
                    if structure_search_enabled
                    else 0.0
                )
                experiment.pop_manager.add_node_rate = (
                    BIPEDAL_ADD_NODE_RATE
                    if structure_search_enabled
                    else 0.0
                )

                active_elites = select_unique_genomes(
                    [screened_champion.genome]
                    + [record.genome for record in anchor_archive],
                    BIPEDAL_ACTIVE_GLOBAL_ELITES,
                )
                experiment.population = experiment.pop_manager.reproduce(
                    experiment.innovation_tracker,
                    global_elites=active_elites,
                    stagnation_scores=anchor_scores,
                )

    experiment.evaluator.close()

    # Überarbeitung von Zanas stand: Der finale Test wählt nicht nach seinen
    # eigenen Ergebnissen. Genau ein zuvor durch Validation gewähltes Genom sieht
    # die unangetasteten Test-Seeds.
    final_record = (
        validation_archive[0]
        if validation_archive
        else anchor_archive[0]
    )
    final_genome = final_record.genome
    robust_rewards = evaluate_genome_on_seeds(
        final_genome,
        BIPEDAL_TEST_SEEDS,
    )
    robust_avg = statistics.fmean(robust_rewards)
    robust_min = min(robust_rewards)
    robust_max = max(robust_rewards)
    robust_std = statistics.pstdev(robust_rewards)

    print(
        f"Robuste Nachevaluation über "
        f"{BIPEDAL_ROBUST_EVAL_EPISODES} unangetastete Episoden: "
        f"Avg Fit = {robust_avg:.2f}, "
        f"Std = {robust_std:.2f}, "
        f"Min Fit = {robust_min:.2f}, "
        f"Max Fit = {robust_max:.2f}"
    )

    if robust_avg >= BIPEDAL_SOLVED_THRESHOLD:
        print("BipedalWalker robust gelöst: Durchschnitt liegt bei mindestens 300.")
    elif solved_during_training:
        print(
            "Der Trainingskandidat wurde bestätigt, erreichte die Schwelle aber "
            "nicht erneut auf den finalen Test-Seeds."
        )
    else:
        print(
            "BipedalWalker verbessert, aber die robuste Durchschnittsfitness "
            "liegt noch unter 300."
        )

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(
        final_genome,
        title=f"Topologie des validierten Genoms - {ENV_NAME}",
    )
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
