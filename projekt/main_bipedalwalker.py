from projekt.experiment_und_datenerfassung import *
import copy
import concurrent.futures
from projekt.experiment_und_datenerfassung import *
from projekt.visualisierung import *
from projekt.gym_umgebung import EnvironmentEvaluator


def evaluate_genome_worker(genome):
    # Isolierte Instanziierung der Umgebung pro Prozess
    evaluator = EnvironmentEvaluator(env_name="BipedalWalker-v3")
    fitness = evaluator.evaluate_genome(genome, max_steps=1600)
    evaluator.close()
    return genome.genome_id, fitness


if __name__ == "__main__":
    ENV_NAME = "BipedalWalker-v3"
    # Erhöhung der Population für den 24-dimensionalen Zustandsraum
    POPULATION_SIZE = 300
    MAX_GENERATIONS = 200

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    best_genome_overall = None
    max_fitness_overall = -float('inf')

    for generation in range(experiment.max_generations):

        # 1. Evaluation der Population (Parallelisiert)
        fitness_scores = {}

        # Initialisierung des Prozess-Pools
        with concurrent.futures.ProcessPoolExecutor() as executor:
            results = executor.map(evaluate_genome_worker, experiment.population)

        # Zuordnung der synchronisierten Ergebnisse zu den lokalen Genom-Instanzen
        for genome, (g_id, fitness) in zip(experiment.population, results):
            fitness_scores[g_id] = fitness

            if fitness > max_fitness_overall:
                max_fitness_overall = fitness
                best_genome_overall = copy.deepcopy(genome)

        # 2. Speziation
        experiment.pop_manager.speciate(experiment.population)

        for s in experiment.pop_manager.species:
            for member in s.members:
                s.fitness_scores[member.genome_id] = fitness_scores[member.genome_id]

        # 3. Fitness-Sharing
        experiment.pop_manager.adjust_fitness()

        # 4. Metrikerfassung
        current_max_fitness = max(fitness_scores.values())
        current_avg_fitness = sum(fitness_scores.values()) / experiment.pop_size
        best_current_genome = max(experiment.population, key=lambda g: fitness_scores[g.genome_id])

        experiment.history["max_fitness"].append(current_max_fitness)
        experiment.history["avg_fitness"].append(current_avg_fitness)
        experiment.history["num_species"].append(len(experiment.pop_manager.species))
        experiment.history["best_genome_nodes"].append(len(best_current_genome.nodes))

        active_conns = len([c for c in best_current_genome.connections.values() if c.enabled])
        experiment.history["best_genome_conns"].append(active_conns)

        # Log-Ausgabe zur Überwachung des Lernfortschritts
        print(f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, "
              f"Species = {len(experiment.pop_manager.species)}, "
              f"Nodes = {len(best_current_genome.nodes)}, Conns = {active_conns}")

        # Abbruchbedingung: Der BipedalWalker gilt ab einer Fitness von 300 als gelöst
        if current_max_fitness >= 300.0:
            break

        # 5. Reproduktion für die Folgegeneration
        if generation < experiment.max_generations - 1:
            experiment.population = experiment.pop_manager.reproduce(experiment.innovation_tracker)

    experiment.evaluator.close()

    # Generierung der grafischen Auswertungen
    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(best_genome_overall, title=f"Topologie des besten Genoms - {ENV_NAME}")