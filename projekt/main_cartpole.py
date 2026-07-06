from projekt.experiment_und_datenerfassung import *
from projekt.visualisierung import *

if __name__ == "__main__":
    # Definition der Hyperparameter gemäß Paper
    ENV_NAME = "CartPole-v1"
    POPULATION_SIZE = 150
    MAX_GENERATIONS = 50

    # Initialisierung des Experiments
    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    # Start der Evolutionsschleife
    best_genome = experiment.run()

    # Generierung der grafischen Auswertungen
    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(best_genome, title=f"Topologie des besten Genoms - {ENV_NAME}")
