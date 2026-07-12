import copy
import concurrent.futures

# GPT Korrektur: Die Main-Datei laesst sich dadurch mit `python -m projekt.main_cartpole`
# und als direkte Datei starten.
try:
    from .experiment_und_datenerfassung import *
    from .visualisierung import *
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from experiment_und_datenerfassung import *
    from visualisierung import *
    from gym_umgebung import EnvironmentEvaluator


def evaluate_genome_worker(genome):
    evaluator = EnvironmentEvaluator(env_name="CartPole-v1")
    fitness = evaluator.evaluate_genome(genome, max_steps=500)
    evaluator.close()
    return genome.genome_id, fitness


if __name__ == "__main__":
    ENV_NAME = "CartPole-v1"
    POPULATION_SIZE = 150
    MAX_GENERATIONS = 50

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    best_genome_overall = None
    max_fitness_overall = -float('inf')

    for generation in range(experiment.max_generations):
        fitness_scores = {}

        with concurrent.futures.ProcessPoolExecutor() as executor:
            results = executor.map(evaluate_genome_worker, experiment.population)

        for genome, (g_id, fitness) in zip(experiment.population, results):
            fitness_scores[g_id] = fitness

            if fitness > max_fitness_overall:s
                max_fitness_overall = fitness
                best_genome_overall = copy.deepcopy(genome)

        experiment.pop_manager.speciate(experiment.population)

        for s in experiment.pop_manager.species:
            for member in s.members:
                s.fitness_scores[member.genome_id] = fitness_scores[member.genome_id]

        experiment.pop_manager.adjust_fitness()

        current_max_fitness = max(fitness_scores.values())
        current_avg_fitness = sum(fitness_scores.values()) / experiment.pop_size
        best_current_genome = max(experiment.population, key=lambda g: fitness_scores[g.genome_id])

        experiment.history["max_fitness"].append(current_max_fitness)
        experiment.history["avg_fitness"].append(current_avg_fitness)
        experiment.history["num_species"].append(len(experiment.pop_manager.species))
        experiment.history["best_genome_nodes"].append(len(best_current_genome.nodes))

        active_conns = len([c for c in best_current_genome.connections.values() if c.enabled])
        experiment.history["best_genome_conns"].append(active_conns)

        print(f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, "
              f"Species = {len(experiment.pop_manager.species)}, "
              f"Nodes = {len(best_current_genome.nodes)}, Conns = {active_conns}")

        if current_max_fitness >= 500.0:
            break

        if generation < experiment.max_generations - 1:
            experiment.population = experiment.pop_manager.reproduce(experiment.innovation_tracker)

    if hasattr(experiment, 'evaluator'):
        experiment.evaluator.close()

    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(best_genome_overall, title=f"Topologie des besten Genoms - {ENV_NAME}")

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