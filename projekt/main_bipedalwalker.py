import copy
import concurrent.futures

# GPT Korrektur: Kein doppelter Import und kompatibel mit Paket- sowie Skriptstart.
try:
    from .experiment_und_datenerfassung import *
    from .visualisierung import *
    from .gym_umgebung import EnvironmentEvaluator
except ImportError:
    from experiment_und_datenerfassung import *
    from visualisierung import *
    from gym_umgebung import EnvironmentEvaluator


BIPEDAL_ENV_NAME = "BipedalWalker-v3"
BIPEDAL_EVAL_EPISODES = 3
BIPEDAL_ROBUST_EVAL_EPISODES = 30
BIPEDAL_MAX_WORKERS = 12
BIPEDAL_EVAL_SEEDS = tuple(2100 + i for i in range(BIPEDAL_EVAL_EPISODES))
BIPEDAL_ROBUST_SEED_BASE = 200_000


def evaluate_genome_worker(task):
    genome, episode_seeds = task
    # Isolierte Instanziierung der Umgebung pro Prozess
    evaluator = EnvironmentEvaluator(env_name=BIPEDAL_ENV_NAME)
    total_fitness = 0.0

    try:
        for seed in episode_seeds:
            total_fitness += evaluator.evaluate_genome(genome, max_steps=1600, seed=seed)
    finally:
        evaluator.close()

    # GPT Korrektur: BipedalWalker ist deutlich verrauschter als CartPole.
    # Der Durchschnitt ueber mehrere Episoden gibt der Selektion ein stabileres Signal.
    return genome.genome_id, total_fitness / len(episode_seeds)


def evaluate_best_genome_robustly(genome, episodes: int = BIPEDAL_ROBUST_EVAL_EPISODES):
    # GPT Korrektur: Wie bei LunarLander ist ein einzelner Spitzenlauf nicht robust;
    # die Nachevaluation prueft, ob der Walker im Durchschnitt wirklich stabil ist.
    evaluator = EnvironmentEvaluator(env_name=BIPEDAL_ENV_NAME)
    rewards = []

    try:
        for episode in range(episodes):
            rewards.append(evaluator.evaluate_genome(
                genome,
                max_steps=1600,
                seed=BIPEDAL_ROBUST_SEED_BASE + episode
            ))
    finally:
        evaluator.close()

    avg_reward = sum(rewards) / len(rewards)
    return avg_reward, min(rewards), max(rewards)


def summarize_population_topology(population):
    node_counts = [len(genome.nodes) for genome in population]
    active_conn_counts = [
        len([conn for conn in genome.connections.values() if conn.enabled])
        for genome in population
    ]
    hidden_genomes = sum(
        1
        for genome in population
        if any(node.node_type.name == "HIDDEN" for node in genome.nodes.values())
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
    # Erhöhung der Population für den 24-dimensionalen Zustandsraum
    POPULATION_SIZE = 300
    MAX_GENERATIONS = 400

    experiment = NEATExperiment(
        env_name=ENV_NAME,
        pop_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS
    )

    # GPT Korrektur: Der erste Lauf blieb bei einer Spezies und minimaler Topologie.
    # Fuer BipedalWalker schuetzen wir neue Strukturen staerker und erhoehen zugleich
    # den Selektionsdruck innerhalb der Spezies.
    # Bei 100 Startverbindungen sind einzelne Strukturinnovationen nach der
    # Normalisierung der Kompatibilitaetsdistanz sehr klein. Hoehere Struktur-
    # koeffizienten und ein niedriger Startschwellwert schuetzen sie frueher.
    experiment.pop_manager.c1 = 3.0
    experiment.pop_manager.c2 = 3.0
    experiment.pop_manager.c3 = 0.4
    experiment.pop_manager.delta_t = 0.25
    experiment.pop_manager.target_species_min = 10
    experiment.pop_manager.target_species_max = 20
    experiment.pop_manager.compatibility_adjust_factor = 1.25
    experiment.pop_manager.survival_rate = 0.3
    experiment.pop_manager.add_connection_rate = 0.08
    experiment.pop_manager.add_node_rate = 0.04
    experiment.pop_manager.weight_perturb_scale = 0.15
    experiment.pop_manager.weight_reset_range = 2.0
    experiment.pop_manager.weight_limit = 5.0

    # Kleine Startgewichte halten die vier tanh-Motorausgaben im fein regelbaren
    # Bereich, statt bereits in Generation 0 ueberwiegend auf +/-1 zu saettigen.
    for genome in experiment.population:
        for connection in genome.connections.values():
            connection.weight *= 0.5

    best_genome_overall = None
    max_fitness_overall = -float('inf')

    for generation in range(experiment.max_generations):

        # 1. Evaluation der Population (Parallelisiert)
        fitness_scores = {}
        generation_found_new_best = False

        # GPT Korrektur: Begrenzte Worker-Anzahl verhindert, dass zu viele Gym/Numpy-
        # Prozesse gleichzeitig Speicher belegen und Windows die Auslagerungsdatei ausgeht.
        with concurrent.futures.ProcessPoolExecutor(max_workers=BIPEDAL_MAX_WORKERS) as executor:
            tasks = [(genome, BIPEDAL_EVAL_SEEDS) for genome in experiment.population]
            results = executor.map(evaluate_genome_worker, tasks)

        # Zuordnung der synchronisierten Ergebnisse zu den lokalen Genom-Instanzen
        for genome, (g_id, fitness) in zip(experiment.population, results):
            fitness_scores[g_id] = fitness

            if fitness > max_fitness_overall:
                max_fitness_overall = fitness
                best_genome_overall = copy.deepcopy(genome)
                generation_found_new_best = True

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
        topology = summarize_population_topology(experiment.population)

        experiment.history["max_fitness"].append(current_max_fitness)
        experiment.history["avg_fitness"].append(current_avg_fitness)
        experiment.history["num_species"].append(len(experiment.pop_manager.species))
        experiment.history["best_genome_nodes"].append(len(best_current_genome.nodes))

        active_conns = len([c for c in best_current_genome.connections.values() if c.enabled])
        experiment.history["best_genome_conns"].append(active_conns)

        # Log-Ausgabe zur Überwachung des Lernfortschritts
        print(f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, "
              f"Species = {len(experiment.pop_manager.species)}, Delta = {experiment.pop_manager.delta_t:.2f}, "
              f"Nodes = {len(best_current_genome.nodes)}, Conns = {active_conns}, "
              f"Pop Max Nodes = {topology['max_nodes']}, Pop Max Conns = {topology['max_conns']}, "
              f"Hidden Genomes = {topology['hidden_genomes']}")

        # Abbruchbedingung: Der BipedalWalker gilt ab einer Fitness von 300 als gelöst
        if current_max_fitness >= 300.0 and generation_found_new_best:
            candidate_avg, _, _ = evaluate_best_genome_robustly(
                best_genome_overall,
                episodes=10
            )
            print(f"Zwischenvalidierung ueber 10 Episoden: Avg Fit = {candidate_avg:.2f}")
            if candidate_avg >= 300.0:
                break

        # 5. Reproduktion für die Folgegeneration
        if generation < experiment.max_generations - 1:
            # GPT Korrektur: Zusaetzlich zum Spezies-Elitismus bleibt der beste
            # Walker dieser Generation unveraendert in der Folgegeneration erhalten.
            experiment.population = experiment.pop_manager.reproduce(
                experiment.innovation_tracker,
                global_elite=best_current_genome
            )

    experiment.evaluator.close()

    if best_genome_overall is not None:
        robust_avg, robust_min, robust_max = evaluate_best_genome_robustly(best_genome_overall)
        print(
            f"Robuste Nachevaluation bestes Genom ueber {BIPEDAL_ROBUST_EVAL_EPISODES} Episoden: "
            f"Avg Fit = {robust_avg:.2f}, Min Fit = {robust_min:.2f}, Max Fit = {robust_max:.2f}"
        )

        if robust_avg >= 300.0:
            print("BipedalWalker robust geloest: Durchschnitt liegt ueber 300.0.")
        else:
            print("BipedalWalker verbessert, aber robuste Durchschnittsfitness liegt noch unter 300.0.")

    # Generierung der grafischen Auswertungen
    visualizer = NEATVisualizer()
    visualizer.plot_metrics(experiment.history)
    visualizer.plot_genome(best_genome_overall, title=f"Topologie des besten Genoms - {ENV_NAME}")
