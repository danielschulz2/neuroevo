import copy
import concurrent.futures
from projekt.experiment_und_datenerfassung import *
from projekt.visualisierung import *
from projekt.gym_umgebung import EnvironmentEvaluator
import genetische_operatoren as gen_ops


def evaluate_genome_worker(genome):
    evaluator = EnvironmentEvaluator(env_name="LunarLander-v3")
    episodes = 5
    total_fitness = 0.0

    for _ in range(episodes):
        total_fitness += evaluator.evaluate_genome(genome, max_steps=1000)

    avg_fitness = total_fitness / episodes
    evaluator.close()
    return genome.genome_id, avg_fitness


if __name__ == "__main__":
    ENV_NAME = "LunarLander-v3"
    POPULATION_SIZE = 200
    MAX_GENERATIONS = 150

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

        print(
            f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, Species = {len(experiment.pop_manager.species)}")

        if current_max_fitness >= 200.0:
            break

        if generation < experiment.max_generations - 1:
            experiment.population = experiment.pop_manager.reproduce(experiment.innovation_tracker)

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
