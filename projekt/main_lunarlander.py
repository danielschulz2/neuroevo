import copy
import concurrent.futures

# GPT Korrektur: Einheitliche Importlogik vermeidet Startprobleme zwischen IDE,
# Paketmodus und direktem Skriptstart.
try:
    from .experiment_und_datenerfassung import *
    from .visualisierung import *
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from experiment_und_datenerfassung import *
    from visualisierung import *
    from gym_umgebung import EnvironmentEvaluator


LUNAR_ENV_NAME = "LunarLander-v3"
LUNAR_EVAL_SEEDS = (1100, 1101, 1102, 1103, 1104)
LUNAR_ROBUST_SEED_BASE = 100_000


def evaluate_genome_worker(task):
    genome, episode_seeds = task
    evaluator = EnvironmentEvaluator(env_name=LUNAR_ENV_NAME)
    total_fitness = 0.0

    for seed in episode_seeds:
        total_fitness += evaluator.evaluate_genome(genome, max_steps=1000, seed=seed)

    avg_fitness = total_fitness / len(episode_seeds)
    evaluator.close()
    return genome.genome_id, avg_fitness


def evaluate_best_genome_robustly(genome, env_name: str, episodes: int = 50, max_steps: int = 1000):
    """
    Bewertet den besten Agenten nach dem Training ueber viele frische Episoden.
    """
    # GPT Korrektur: LunarLander ist stochastisch; der Durchschnitt ueber viele
    # Episoden ist aussagekraeftiger als ein einzelner sehr guter Trainingslauf.
    evaluator = EnvironmentEvaluator(env_name=env_name)
    rewards = []

    try:
        for episode in range(episodes):
            rewards.append(evaluator.evaluate_genome(
                genome,
                max_steps=max_steps,
                seed=LUNAR_ROBUST_SEED_BASE + episode
            ))
    finally:
        evaluator.close()

    avg_reward = sum(rewards) / len(rewards)
    return avg_reward, min(rewards), max(rewards)


if __name__ == "__main__":
    ENV_NAME = LUNAR_ENV_NAME
    POPULATION_SIZE = 200
    MAX_GENERATIONS = 150
    ROBUST_EVAL_EPISODES = 50

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    # Moderate, automatisch nachgeregelte Speziation schuetzt Innovationen,
    # ohne die Population in Ein-Personen-Spezies zu fragmentieren.
    # Der vorherige Lauf zeigte den stabilen Zielbereich bei Delta etwa 0.5.
    # Direkt dort zu starten vermeidet rund 30 Generationen mit nur einer Spezies.
    experiment.pop_manager.c1 = 2.0
    experiment.pop_manager.c2 = 2.0
    experiment.pop_manager.c3 = 0.4
    experiment.pop_manager.delta_t = 0.55
    experiment.pop_manager.target_species_min = 8
    experiment.pop_manager.target_species_max = 15
    experiment.pop_manager.compatibility_adjust_factor = 1.25
    experiment.pop_manager.survival_rate = 0.3
    experiment.pop_manager.add_connection_rate = 0.15
    experiment.pop_manager.add_node_rate = 0.08
    experiment.pop_manager.weight_perturb_scale = 0.50
    experiment.pop_manager.weight_reset_range = 5.0
    experiment.pop_manager.weight_limit = 8.0

    best_genome_overall = None
    max_fitness_overall = -float('inf')

    for generation in range(experiment.max_generations):
        fitness_scores = {}
        generation_found_new_best = False

        with concurrent.futures.ProcessPoolExecutor() as executor:
            tasks = [(genome, LUNAR_EVAL_SEEDS) for genome in experiment.population]
            results = executor.map(evaluate_genome_worker, tasks)

        for genome, (g_id, fitness) in zip(experiment.population, results):
            fitness_scores[g_id] = fitness
            if fitness > max_fitness_overall:
                max_fitness_overall = fitness
                best_genome_overall = copy.deepcopy(genome)
                generation_found_new_best = True

        experiment.pop_manager.speciate(experiment.population)
        for s in experiment.pop_manager.species:
            for member in s.members:
                s.fitness_scores[member.genome_id] = fitness_scores[member.genome_id]

        experiment.pop_manager.adjust_fitness()

        # 2. Selektionsdruck anpassen (in speciation_populationsverwaltung.py
        # oder hier logisch steuerbar durch die Reproduktions-Logik)
        # Bitte stellen Sie sicher, dass in speciation_populationsverwaltung.py
        # survival_count = max(1, math.ceil(len(s.members) * 0.5)) gesetzt ist.

        current_max_fitness = max(fitness_scores.values())
        current_avg_fitness = sum(fitness_scores.values()) / experiment.pop_size

        best_current_genome = max(
            experiment.population,
            key=lambda g: fitness_scores[g.genome_id]
        )

        experiment.history["max_fitness"].append(current_max_fitness)
        experiment.history["avg_fitness"].append(current_avg_fitness)
        experiment.history["num_species"].append(
            len(experiment.pop_manager.species)
        )
        experiment.history["best_genome_nodes"].append(
            len(best_current_genome.nodes)
        )

        active_conns = len([
            conn
            for conn in best_current_genome.connections.values()
            if conn.enabled
        ])

        experiment.history["best_genome_conns"].append(active_conns)

        print(
            f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, "
            f"Avg Fit = {current_avg_fitness:.2f}, "
            f"Species = {len(experiment.pop_manager.species)}, "
            f"Delta = {experiment.pop_manager.delta_t:.2f}"
        )

        # Ein Trainingsdurchschnitt ueber 200 beendet den Lauf erst, wenn der
        # Kandidat auch auf separaten Validierungsseeds stabil bleibt.
        if current_max_fitness >= 200.0 and generation_found_new_best:
            candidate_avg, _, _ = evaluate_best_genome_robustly(
                best_genome_overall,
                ENV_NAME,
                episodes=20,
                max_steps=1000
            )
            print(f"Zwischenvalidierung ueber 20 Episoden: Avg Fit = {candidate_avg:.2f}")
            if candidate_avg >= 200.0:
                break

        if generation < experiment.max_generations - 1:
            experiment.population = experiment.pop_manager.reproduce(
                experiment.innovation_tracker,
                global_elite=best_current_genome
            )

    if best_genome_overall is not None:
        robust_avg, robust_min, robust_max = evaluate_best_genome_robustly(
            best_genome_overall,
            ENV_NAME,
            episodes=ROBUST_EVAL_EPISODES,
            max_steps=1000
        )

        print(
            f"Robuste Nachevaluation bestes Genom ueber {ROBUST_EVAL_EPISODES} Episoden: "
            f"Avg Fit = {robust_avg:.2f}, Min Fit = {robust_min:.2f}, Max Fit = {robust_max:.2f}"
        )

        if robust_avg >= 200.0:
            print("LunarLander robust geloest: Durchschnitt liegt ueber 200.0.")
        else:
            print("LunarLander-Kandidat gefunden, aber robuste Durchschnittsfitness liegt noch unter 200.0.")

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(best_genome_overall, title=f"Topologie des besten Genoms - {ENV_NAME}")
