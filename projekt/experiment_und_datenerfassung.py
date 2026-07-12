import concurrent.futures
import copy
from typing import Dict, List, Any

# GPT Korrektur: Relative Imports sind fuer `python -m projekt...` korrekt; der
# Fallback verhindert Brueche bei direktem Start aus dem Projektordner.
try:
    from .speziation_populationsverwaltung import *
    from .gym_umgebung import *
except ImportError:
    from speziation_populationsverwaltung import *
    from gym_umgebung import *

# Globaler Cache für den jeweiligen Worker-Prozess
_local_evaluator = None


def evaluate_genome_task(args):
    global _local_evaluator
    genome, env_name, max_steps = args

    # Umgebung wird nur einmalig pro Prozess initialisiert und offengehalten
    if _local_evaluator is None:
        _local_evaluator = EnvironmentEvaluator(env_name)

    fitness = _local_evaluator.evaluate_genome(genome, max_steps=max_steps)
    return genome.genome_id, fitness


class NEATExperiment:
    def __init__(
        self,
        env_name: str,
        pop_size: int,
        max_generations: int,
        initial_weight_scale: float = 1.0,
    ):
        self.env_name = env_name
        self.pop_size = pop_size
        self.max_generations = max_generations

        self.innovation_tracker = InnovationTracker()
        self.pop_manager = PopulationManager(pop_size)
        self.evaluator = EnvironmentEvaluator(env_name)

        self.population = create_minimal_population(
            pop_size,
            self.evaluator.obs_dim,
            self.evaluator.action_dim,
            self.innovation_tracker,
            initial_weight_scale=initial_weight_scale,
        )

        self.history: Dict[str, List[Any]] = {
            "max_fitness": [],
            "avg_fitness": [],
            "num_species": [],
            "best_genome_nodes": [],
            "best_genome_conns": [],
            # Überarbeitung von Zanas stand: Diese optionalen Reihen trennen
            # breite Populationsverbesserung, robuste Elite und Topologie-Bloat.
            "median_fitness": [],
            "top10_avg_fitness": [],
            "validation_mean": [],
            "validation_std": [],
            "validation_min": [],
            "validation_best_so_far": [],
            "anchor_avg_fitness": [],
            "rotating_avg_fitness": [],
            "screen_champion_fitness": [],
            "screen_champion_min": [],
            "screen_champion_std": [],
            "population_avg_nodes": [],
            "population_max_nodes": [],
            "population_avg_active_conns": [],
            "population_max_active_conns": [],
            "population_avg_total_conns": [],
            "population_max_total_conns": [],
            "hidden_genome_fraction": [],
        }

    def run(self) -> Genome:
        best_genome_overall = None
        max_fitness_overall = -float('inf')

        # Executor einmalig für die gesamte Evolutionslaufzeit öffnen
        with concurrent.futures.ProcessPoolExecutor() as executor:
            for generation in range(self.max_generations):
                fitness_scores = {}
                raw_fitness_scores = {}

                args_list = [(genome, self.env_name, 1600) for genome in self.population]

                # Chunksize zur Reduktion des Interprozess-Kommunikations-Overheads
                results = executor.map(evaluate_genome_task, args_list, chunksize=10)

                for genome_id, raw_fitness in results:
                    shifted_fitness = max(0.1, raw_fitness + 300.0)
                    fitness_scores[genome_id] = shifted_fitness
                    raw_fitness_scores[genome_id] = raw_fitness

                    if raw_fitness > max_fitness_overall:
                        max_fitness_overall = raw_fitness
                        best_genome_overall = copy.deepcopy(
                            next(g for g in self.population if g.genome_id == genome_id))

                self.pop_manager.speciate(self.population)

                for s in self.pop_manager.species:
                    for member in s.members:
                        s.fitness_scores[member.genome_id] = fitness_scores[member.genome_id]

                self.pop_manager.adjust_fitness()

                current_max_fitness = max(raw_fitness_scores.values())
                current_avg_fitness = sum(raw_fitness_scores.values()) / self.pop_size
                best_current_genome = max(self.population, key=lambda g: fitness_scores[g.genome_id])

                self.history["max_fitness"].append(current_max_fitness)
                self.history["avg_fitness"].append(current_avg_fitness)
                self.history["num_species"].append(len(self.pop_manager.species))
                self.history["best_genome_nodes"].append(len(best_current_genome.nodes))

                active_conns = len([c for c in best_current_genome.connections.values() if c.enabled])
                self.history["best_genome_conns"].append(active_conns)

                print(f"Gen {generation}: Max Fit = {current_max_fitness:.2f}, Avg Fit = {current_avg_fitness:.2f}, "
                      f"Species = {len(self.pop_manager.species)}, "
                      f"Nodes = {len(best_current_genome.nodes)}, Conns = {active_conns}")

                if current_max_fitness >= 300.0:
                    break

                if generation < self.max_generations - 1:
                    self.population = self.pop_manager.reproduce(self.innovation_tracker)

        return best_genome_overall
