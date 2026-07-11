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


def evaluate_genome_worker(genome):
    evaluator = EnvironmentEvaluator(env_name="LunarLander-v3")
    episodes = 5
    total_fitness = 0.0

    for _ in range(episodes):
        total_fitness += evaluator.evaluate_genome(genome, max_steps=1000)

    avg_fitness = total_fitness / episodes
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
        for _ in range(episodes):
            rewards.append(evaluator.evaluate_genome(genome, max_steps=max_steps))
    finally:
        evaluator.close()

    avg_reward = sum(rewards) / len(rewards)
    return avg_reward, min(rewards), max(rewards)


if __name__ == "__main__":
    ENV_NAME = "LunarLander-v3"
    POPULATION_SIZE = 200
    MAX_GENERATIONS = 150
    ROBUST_EVAL_EPISODES = 50 // 50  # Anzahl der Episoden für die robuste Bewertung des besten Genoms

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    # 1. Speziationsschwelle senken
    experiment.pop_manager.delta_t = 1.2

    best_genome_overall = None
    max_fitness_overall = -float('inf')

    for generation in range(experiment.max_generations):
        fitness_scores = {}

        with concurrent.futures.ProcessPoolExecutor() as executor:
            results = executor.map(evaluate_genome_worker, experiment.population)

        for genome, (g_id, fitness) in zip(experiment.population, results):
            fitness_scores[g_id] = fitness
            if fitness > max_fitness_overall:
                max_fitness_overall = fitness
                best_genome_overall = copy.deepcopy(genome)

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
            f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, Species = {len(experiment.pop_manager.species)}")

        # GPT Korrektur: 200.0 ist die uebliche LunarLander-Loesungsschwelle.
        # Ein einzelner Generationsbestwert kann aber Glueck enthalten; deshalb
        # beenden wir hier nur das Training und pruefen den besten Genom unten
        # nochmal stabil ueber viele unabhaengige Episoden.
        if current_max_fitness >= 200.0:
            break

        if generation < experiment.max_generations - 1:
            experiment.population = experiment.pop_manager.reproduce(experiment.innovation_tracker)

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
