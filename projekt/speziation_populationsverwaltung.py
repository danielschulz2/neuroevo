import copy
import math
import random
import statistics
from typing import Dict, List

# GPT Korrektur: Relative Imports stabilisieren Paketstarts; der Fallback ist fuer
# direkte Skriptstarts aus dem Projektordner gedacht.
try:
    from .genetische_operatoren import *
except ImportError:
    from genetische_operatoren import *


def allocate_offspring_counts(
    species_scores: Dict[int, float],
    population_size: int,
    minimum_per_species: int = 1,
) -> Dict[int, int]:
    """
    Verteilt eine feste Populationsgröße translationsinvariant per Largest Remainder.

    Negative Gym-Rewards werden per Min-Max-Normalisierung behandelt. Anders als
    die frühere Verschiebung hängt der Selektionsdruck dadurch nicht davon ab, ob
    die schlechteste verrauschte Spezies bei -110 oder -100 liegt.
    """
    if population_size < 0:
        raise ValueError("population_size darf nicht negativ sein.")
    if minimum_per_species < 0:
        raise ValueError("minimum_per_species darf nicht negativ sein.")
    if not species_scores:
        return {}
    if any(not math.isfinite(score) for score in species_scores.values()):
        raise ValueError("Speziesfitness muss endlich sein.")

    ranked_ids = sorted(
        species_scores,
        key=lambda species_id: (-species_scores[species_id], species_id),
    )

    # Falls mehr Spezies als Plätze existieren, überleben deterministisch die
    # aktuell stärksten Spezies mit je einem Nachkommen.
    if population_size < len(ranked_ids) * minimum_per_species:
        counts = {species_id: 0 for species_id in ranked_ids}
        places_left = population_size
        for _ in range(minimum_per_species):
            for species_id in ranked_ids:
                if places_left == 0:
                    break
                counts[species_id] += 1
                places_left -= 1
        return counts

    counts = {
        species_id: minimum_per_species
        for species_id in ranked_ids
    }
    remaining = population_size - sum(counts.values())
    if remaining == 0:
        return counts

    values = list(species_scores.values())
    minimum = min(values)
    maximum = max(values)

    if math.isclose(minimum, maximum, rel_tol=1e-12, abs_tol=1e-12):
        weights = {species_id: 1.0 for species_id in ranked_ids}
    else:
        fitness_range = maximum - minimum
        # Eine kleine Grundchance bewahrt Vielfalt, ohne den schlechtesten Wert
        # zum numerischen Nullpunkt der gesamten Reproduktion zu machen.
        weights = {
            species_id: 0.05 + (
                (species_scores[species_id] - minimum) / fitness_range
            )
            for species_id in ranked_ids
        }

    total_weight = sum(weights.values())
    exact = {
        species_id: remaining * weights[species_id] / total_weight
        for species_id in ranked_ids
    }
    floors = {
        species_id: math.floor(exact[species_id])
        for species_id in ranked_ids
    }
    for species_id, amount in floors.items():
        counts[species_id] += amount

    left = population_size - sum(counts.values())
    remainder_order = sorted(
        ranked_ids,
        key=lambda species_id: (
            -(exact[species_id] - floors[species_id]),
            -species_scores[species_id],
            species_id,
        ),
    )
    for species_id in remainder_order[:left]:
        counts[species_id] += 1

    return counts


class Species:
    """
    Kapselt eine Spezies zur Gruppierung topologisch ähnlicher Genome.
    """

    def __init__(self, species_id: int, representative: Genome):
        self.species_id = species_id
        self.representative = representative
        self.members: List[Genome] = [representative]
        self.fitness_scores: Dict[int, float] = {}
        self.adjusted_fitness: Dict[int, float] = {}
        self.max_fitness = -float('inf')
        self.max_fitness_history = -float('inf')
        self.generations_without_improvement = 0

    def add_member(self, genome: Genome):
        self.members.append(genome)

    def reset_for_new_generation(self):
        """
        Wählt einen neuen zufälligen Repräsentanten für die nächste Generation und leert die Mitgliederliste.
        """
        if self.members:
            self.representative = random.choice(self.members)
        self.members = []
        self.fitness_scores.clear()
        self.adjusted_fitness.clear()


class PopulationManager:
    """
    Verwaltet die Speziation, das Fitness-Sharing und die Reproduktion der Gesamtpopulation.
    """

    def __init__(self, pop_size: int, c1: float = 2.0, c2: float = 2.0, c3: float = 1.0, delta_t: float = 4.0):
        self.pop_size = pop_size
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.delta_t = delta_t
        self.species: List[Species] = []
        self.next_species_id = 1
        self.next_genome_id = pop_size + 1
        self.survival_rate = 0.5
        self.weight_mutation_rate = 0.8
        self.connection_weight_mutation_rate = 0.10
        self.weight_perturb_sigma = 0.10
        self.weight_reset_rate = 0.02
        self.weight_reset_scale = 0.50
        self.weight_limit = 3.0
        # Benchmark-spezifische Main-Dateien können diese Raten wie bisher
        # überschreiben; BipedalWalker setzt bewusst deutlich kleinere Werte.
        self.add_connection_rate = 0.5
        self.add_node_rate = 0.3
        self.reenable_connection_rate = 0.02
        self.new_connection_weight_scale = 0.50
        self.max_stagnation = 20
        self.protected_species_count = 2
        self.species_elitism = 1
        self.minimum_species_offspring = 1
        self.target_species_count = None
        self.compatibility_adjustment_rate = 0.05

    def calculate_compatibility(self, genome1: Genome, genome2: Genome) -> float:
        g1_innovations = set(genome1.connections.keys())
        g2_innovations = set(genome2.connections.keys())

        if not g1_innovations and not g2_innovations:
            return 0.0

        max_innov_g1 = max(g1_innovations) if g1_innovations else 0
        max_innov_g2 = max(g2_innovations) if g2_innovations else 0

        disjoint = 0
        excess = 0
        matching_weight_diff = 0.0
        matching_count = 0

        for innov_num, conn1 in genome1.connections.items():
            if innov_num in g2_innovations:
                matching_count += 1
                matching_weight_diff += abs(conn1.weight - genome2.connections[innov_num].weight)
            elif innov_num > max_innov_g2:
                excess += 1
            else:
                disjoint += 1

        for innov_num in genome2.connections.keys():
            if innov_num not in g1_innovations:
                if innov_num > max_innov_g1:
                    excess += 1
                else:
                    disjoint += 1

        # N wird auf 1 gesetzt, wenn beide Genome weniger als 20 Gene haben (Paper-Spezifikation)
        n = max(len(g1_innovations), len(g2_innovations))
        if n < 20:
            n = 1

        weight_diff_avg = (matching_weight_diff / matching_count) if matching_count > 0 else 0.0

        delta = (self.c1 * excess / n) + (self.c2 * disjoint / n) + (self.c3 * weight_diff_avg)
        return delta

    def speciate(self, population: List[Genome]):
        """
        Gruppiert Genome anhand von delta_t. Ein Genom wird in die erste Spezies einsortiert,
        deren Repräsentant eine Distanz kleiner als der Schwellenwert aufweist. Findet sich keine kompatible Spezies,
        wird eine neue instantiiert.
        """
        for s in self.species:
            s.reset_for_new_generation()

        for genome in population:
            placed = False
            for s in self.species:
                if self.calculate_compatibility(genome, s.representative) < self.delta_t:
                    s.add_member(genome)
                    placed = True
                    break

            if not placed:
                new_species = Species(self.next_species_id, genome)
                self.next_species_id += 1
                self.species.append(new_species)

        # Entfernung ausgestorbener Spezies (Spezies ohne Mitglieder)
        self.species = [s for s in self.species if s.members]

        # Überarbeitung von Zanas stand: Optional wird die Schwelle langsam auf
        # eine Zielzahl von Spezies geregelt, statt dauerhaft einen zufällig
        # passenden festen Wert zu verwenden.
        if self.target_species_count is not None:
            tolerance = 1
            if len(self.species) > self.target_species_count + tolerance:
                self.delta_t += self.compatibility_adjustment_rate
            elif len(self.species) < self.target_species_count - tolerance:
                self.delta_t = max(
                    0.05,
                    self.delta_t - self.compatibility_adjustment_rate,
                )

    def adjust_fitness(self):
        """
        Teilt die unbereinigte Fitness (raw fitness) jedes Genoms durch die Anzahl der Individuen in seiner Spezies,
        um die Dominanz einzelner Spezies zu limitieren (Explizites Fitness-Sharing).
        """
        for s in self.species:
            species_size = len(s.members)
            for genome in s.members:
                raw_fitness = s.fitness_scores[genome.genome_id]
                s.adjusted_fitness[genome.genome_id] = raw_fitness / species_size

    @staticmethod
    def _genome_signature(genome: Genome):
        """Vergleicht Genome unabhängig von ihrer laufenden genome_id."""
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

    @staticmethod
    def _species_score(species: Species, score_map: Dict[int, float]) -> float:
        values = [
            score_map[member.genome_id]
            for member in species.members
            if member.genome_id in score_map
        ]
        if not values:
            raise ValueError(
                f"Keine Fitnesswerte für Spezies {species.species_id} vorhanden."
            )
        return statistics.fmean(values)

    @staticmethod
    def _species_progress_score(
        species: Species,
        score_map: Dict[int, float],
    ) -> float:
        values = sorted(
            (
                score_map[member.genome_id]
                for member in species.members
                if member.genome_id in score_map
            ),
            reverse=True,
        )
        if not values:
            raise ValueError(
                f"Keine Stagnationswerte für Spezies {species.species_id} vorhanden."
            )
        top_count = max(1, math.ceil(len(values) * 0.20))
        return statistics.fmean(values[:top_count])

    @staticmethod
    def _select_parent(species: Species, parents: List[Genome]) -> Genome:
        """Kleine Turnierselektion statt Gleichverteilung im gesamten Survivor-Pool."""
        tournament_size = min(3, len(parents))
        candidates = random.sample(parents, tournament_size)
        return max(
            candidates,
            key=lambda genome: species.fitness_scores[genome.genome_id],
        )

    def _mutate_child(
        self,
        child: Genome,
        innovation_tracker: InnovationTracker,
    ) -> None:
        if random.random() < self.weight_mutation_rate:
            GeneticOperators.mutate_weights(
                child,
                connection_mutation_rate=self.connection_weight_mutation_rate,
                perturb_sigma=self.weight_perturb_sigma,
                reset_rate=self.weight_reset_rate,
                reset_scale=self.weight_reset_scale,
                weight_limit=self.weight_limit,
            )

        if random.random() < self.reenable_connection_rate:
            GeneticOperators.mutate_reenable_connection(child)

        # Überarbeitung von Zanas stand: Pro Kind wird höchstens eine neue
        # Struktur erzeugt. Das verhindert das irreversible Bloat des alten Laufs.
        structure_roll = random.random()
        if structure_roll < self.add_node_rate:
            GeneticOperators.mutate_add_node(child, innovation_tracker)
        elif structure_roll < self.add_node_rate + self.add_connection_rate:
            GeneticOperators.mutate_add_connection(
                child,
                innovation_tracker,
                weight_scale=self.new_connection_weight_scale,
            )

    def reproduce(
        self,
        innovation_tracker: InnovationTracker,
        global_elite: Genome = None,
        global_elites: List[Genome] = None,
        stagnation_scores: Dict[int, float] = None,
    ) -> List[Genome]:
        """
        Generiert die Folgegeneration durch Selektion, Crossover und Mutation.

        ``stagnation_scores`` kann für stochastische Umgebungen eine zwischen
        Generationen vergleichbare Anchor-Fitness enthalten. Ohne Angabe wird die
        reguläre Fitness verwendet.
        """
        if not self.species:
            raise ValueError("Vor der Reproduktion muss die Population speziiert sein.")

        for rate_name in (
            "survival_rate",
            "weight_mutation_rate",
            "connection_weight_mutation_rate",
            "weight_reset_rate",
            "add_connection_rate",
            "add_node_rate",
            "reenable_connection_rate",
        ):
            rate = getattr(self, rate_name)
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{rate_name} muss zwischen 0 und 1 liegen.")
        if self.add_connection_rate + self.add_node_rate > 1.0:
            raise ValueError("Die kombinierten Strukturraten dürfen 1 nicht überschreiten.")

        next_generation = []
        progress_scores = stagnation_scores or {
            genome_id: fitness
            for species in self.species
            for genome_id, fitness in species.fitness_scores.items()
        }

        species_progress = {
            species.species_id: self._species_progress_score(
                species,
                progress_scores,
            )
            for species in self.species
            if species.members
        }
        protected_species_ids = {
            species_id
            for species_id, _ in sorted(
                species_progress.items(),
                key=lambda item: (-item[1], item[0]),
            )[:self.protected_species_count]
        }

        reproducing_species = []
        for species in self.species:
            if not species.members:
                continue

            current_progress = species_progress[species.species_id]
            if current_progress > species.max_fitness_history + 1e-9:
                species.max_fitness_history = current_progress
                species.generations_without_improvement = 0
            else:
                species.generations_without_improvement += 1

            is_stagnant = (
                species.generations_without_improvement >= self.max_stagnation
                and species.species_id not in protected_species_ids
            )
            if not is_stagnant:
                reproducing_species.append(species)

        # Mindestens die aktuell besten Spezies bleiben immer reproduktionsfähig.
        if not reproducing_species:
            best_species_id = max(
                species_progress,
                key=species_progress.get,
            )
            reproducing_species = [
                species
                for species in self.species
                if species.species_id == best_species_id
            ]

        elite_sources = []
        if global_elite is not None:
            elite_sources.append(global_elite)
        if global_elites:
            elite_sources.extend(global_elites)

        unique_elites = []
        seen_elites = set()
        for elite_source in elite_sources:
            signature = self._genome_signature(elite_source)
            if signature in seen_elites:
                continue
            seen_elites.add(signature)
            unique_elites.append(elite_source)
        unique_elites = unique_elites[:self.pop_size]

        regular_population_size = self.pop_size - len(unique_elites)
        species_reproduction_fitness = {
            species.species_id: self._species_score(
                species,
                species.fitness_scores,
            )
            for species in reproducing_species
        }

        # Überarbeitung von Zanas stand: Min-Max-Normalisierung und Largest
        # Remainder ersetzen die instabile Worst-Fitness-Verschiebung sowie Filler
        # aus eventuell bereits stagnierenden Spezies.
        offspring_counts = allocate_offspring_counts(
            species_reproduction_fitness,
            regular_population_size,
            minimum_per_species=self.minimum_species_offspring,
        )

        for species in reproducing_species:
            offspring_count = offspring_counts.get(species.species_id, 0)
            if offspring_count <= 0:
                continue

            species.members.sort(
                key=lambda genome: species.fitness_scores[genome.genome_id],
                reverse=True,
            )

            elite_count = min(
                self.species_elitism,
                offspring_count,
                len(species.members),
            )
            for elite_index in range(elite_count):
                elite = copy.deepcopy(species.members[elite_index])
                elite.genome_id = self.next_genome_id
                self.next_genome_id += 1
                next_generation.append(elite)
            offspring_count -= elite_count

            survival_count = max(
                1,
                math.ceil(len(species.members) * self.survival_rate),
            )
            parents = species.members[:survival_count]

            for _ in range(offspring_count):
                if random.random() < 0.25 or len(parents) == 1:
                    child = copy.deepcopy(
                        self._select_parent(species, parents)
                    )
                    child.genome_id = self.next_genome_id
                    self.next_genome_id += 1
                else:
                    parent1 = self._select_parent(species, parents)
                    parent2 = self._select_parent(species, parents)
                    child = GeneticOperators.crossover(
                        parent1,
                        parent2,
                        species.fitness_scores[parent1.genome_id],
                        species.fitness_scores[parent2.genome_id],
                        self.next_genome_id,
                    )
                    self.next_genome_id += 1

                self._mutate_child(child, innovation_tracker)
                next_generation.append(child)

        for elite_source in unique_elites:
            elite = copy.deepcopy(elite_source)
            elite.genome_id = self.next_genome_id
            self.next_genome_id += 1
            next_generation.append(elite)

        if len(next_generation) != self.pop_size:
            raise RuntimeError(
                "Interner Fehler bei der Nachkommenverteilung: "
                f"{len(next_generation)} statt {self.pop_size}."
            )

        return next_generation
