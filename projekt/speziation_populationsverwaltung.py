import copy
import math
import random
from typing import Dict, List

# GPT Korrektur: Relative Imports stabilisieren Paketstarts; der Fallback ist fuer
# direkte Skriptstarts aus dem Projektordner gedacht.
try:
    from .genetische_operatoren import *
except ImportError:
    from genetische_operatoren import *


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

    def __init__(self, pop_size: int, c1: float = 1.0, c2: float = 1.0, c3: float = 0.4, delta_t: float = 3.0):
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
        self.weight_perturb_scale = 0.5
        self.weight_reset_range = 5.0
        self.weight_limit = 8.0
        self.add_connection_rate = 0.05
        self.add_node_rate = 0.03
        self.target_species_min = None
        self.target_species_max = None
        self.compatibility_adjust_factor = 1.05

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

        # Eine optionale Zielspanne verhindert sowohl eine einzige dominante
        # Spezies als auch eine Fragmentierung in fast individuelle Spezies.
        num_species = len(self.species)
        if self.target_species_max is not None and num_species > self.target_species_max:
            self.delta_t *= self.compatibility_adjust_factor
        elif self.target_species_min is not None and num_species < self.target_species_min:
            self.delta_t /= self.compatibility_adjust_factor
        self.delta_t = max(0.1, self.delta_t)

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

    def reproduce(self, innovation_tracker: InnovationTracker, global_elite: Genome = None) -> List[Genome]:
        """
        Generiert die Folgegeneration durch Selektion, Crossover und Mutation.
        """
        next_generation = []
        reproducing_species = []
        ranked_species = sorted(
            [s for s in self.species if s.members],
            key=lambda s: max(s.fitness_scores.values()),
            reverse=True
        )
        protected_species_ids = {s.species_id for s in ranked_species[:2]}

        for s in self.species:
            if not s.members:
                continue

            # Stagnation prüfen (15 Generationen ohne Verbesserung)
            current_max = max(s.fitness_scores.values())
            if current_max > s.max_fitness_history:
                s.max_fitness_history = current_max
                s.generations_without_improvement = 0
            else:
                s.generations_without_improvement += 1

            # Die aktuell zwei staerksten Spezies bleiben als Suchanker erhalten.
            # Andernfalls kann bei laengeren Plateaus sogar die Spezies des globalen
            # Champions vollstaendig von regulärer Reproduktion ausgeschlossen werden.
            if (s.generations_without_improvement >= 15
                    and s.species_id not in protected_species_ids):
                continue  # Spezies reproduziert sich nicht weiter

            reproducing_species.append(s)

        # GPT Korrektur: Stagnierende Spezies werden vor der Quotenberechnung entfernt;
        # sonst geht Fortpflanzungsbudget verloren und die Auffuell-Logik klont zufaellig.
        species_reproduction_fitness = {
            s.species_id: sum(s.adjusted_fitness.values())
            for s in reproducing_species
        }
        if species_reproduction_fitness:
            min_species_fitness = min(species_reproduction_fitness.values())
            if min_species_fitness <= 0.0:
                # GPT Korrektur: BipedalWalker liefert lange negative Fitnesswerte.
                # Ohne Verschiebung waere die Gesamtsumme <= 0 und es gaebe keine
                # regulaeren Nachkommen mit Strukturmutationen.
                shift = abs(min_species_fitness) + 0.1
                species_reproduction_fitness = {
                    species_id: fitness + shift
                    for species_id, fitness in species_reproduction_fitness.items()
                }

        total_adjusted_fitness = sum(species_reproduction_fitness.values())

        # Nachkommen mit dem Largest-Remainder-Verfahren verteilen. Rundungsreste
        # gehen damit an Spezies statt an spaetere globale Top-5-Klone.
        offspring_by_species = {s.species_id: 0 for s in reproducing_species}
        if reproducing_species:
            if total_adjusted_fitness > 0.0:
                exact_quotas = {
                    s.species_id: (
                        species_reproduction_fitness[s.species_id]
                        / total_adjusted_fitness
                        * self.pop_size
                    )
                    for s in reproducing_species
                }
            else:
                equal_quota = self.pop_size / len(reproducing_species)
                exact_quotas = {s.species_id: equal_quota for s in reproducing_species}

            offspring_by_species = {
                species_id: math.floor(quota)
                for species_id, quota in exact_quotas.items()
            }
            remaining = self.pop_size - sum(offspring_by_species.values())
            remainder_order = sorted(
                exact_quotas,
                key=lambda species_id: exact_quotas[species_id] - offspring_by_species[species_id],
                reverse=True
            )
            for species_id in remainder_order[:remaining]:
                offspring_by_species[species_id] += 1

        for s in reproducing_species:
            offspring_count = offspring_by_species[s.species_id]

            # Sortierung der Mitglieder nach unbereinigter Fitness (absteigend)
            s.members.sort(key=lambda g: s.fitness_scores[g.genome_id], reverse=True)

            # Elitismus: Champion übernehmen, falls Speziesgröße > 5
            if len(s.members) > 5 and offspring_count > 0:
                elite = copy.deepcopy(s.members[0])
                elite.genome_id = self.next_genome_id
                self.next_genome_id += 1
                next_generation.append(elite)
                offspring_count -= 1

            # Eliminierung der schwächsten Individuen (untere X Prozent - im Paper typischerweise nicht für Reproduktion
            # genutzt)
            survival_count = max(1, math.ceil(len(s.members) * self.survival_rate))
            parents = s.members[:survival_count]

            for _ in range(offspring_count):
                if random.random() < 0.25 or len(parents) == 1:
                    # 25% Mutation ohne Crossover (Klonen mit Deepcopy)
                    child = copy.deepcopy(parents[random.randint(0, len(parents) - 1)])
                    child.genome_id = self.next_genome_id
                    self.next_genome_id += 1
                else:
                    # Crossover (erzeugt intern bereits ein neues Objekt mit neuer ID)
                    p1 = random.choice(parents)
                    p2 = random.choice(parents)
                    fit1 = s.fitness_scores[p1.genome_id]
                    fit2 = s.fitness_scores[p2.genome_id]
                    child = GeneticOperators.crossover(p1, p2, fit1, fit2, self.next_genome_id)
                    self.next_genome_id += 1

                # Mutationen anwenden
                if random.random() < self.weight_mutation_rate:
                    GeneticOperators.mutate_weights(
                        child,
                        self.weight_perturb_scale,
                        self.weight_reset_range,
                        self.weight_limit
                    )
                if random.random() < self.add_connection_rate:
                    GeneticOperators.mutate_add_connection(child, innovation_tracker)
                if random.random() < self.add_node_rate:
                    GeneticOperators.mutate_add_node(child, innovation_tracker)

                next_generation.append(child)

        # Sicherheitsfallback, falls alle Spezies gleichzeitig als stagnierend
        # ausgeschlossen wurden. Im regulaeren Fall ist die Population bereits voll.
        ranked_members = sorted(
            [member for species in self.species for member in species.members],
            key=lambda g: next(
                species.fitness_scores[g.genome_id]
                for species in self.species
                if g.genome_id in species.fitness_scores
            ),
            reverse=True
        )

        while len(next_generation) < self.pop_size:
            # GPT Korrektur: Rundungsverluste werden mit starken Individuen aufgefuellt,
            # nicht mit dem ersten Mitglied der ersten Spezies.
            filler = copy.deepcopy(random.choice(ranked_members[:max(1, min(5, len(ranked_members)))]))
            filler.genome_id = self.next_genome_id
            self.next_genome_id += 1
            if random.random() < self.weight_mutation_rate:
                GeneticOperators.mutate_weights(
                    filler,
                    self.weight_perturb_scale,
                    self.weight_reset_range,
                    self.weight_limit
                )
            if random.random() < self.add_connection_rate:
                GeneticOperators.mutate_add_connection(filler, innovation_tracker)
            if random.random() < self.add_node_rate:
                GeneticOperators.mutate_add_node(filler, innovation_tracker)
            next_generation.append(filler)

        if global_elite is not None and next_generation:
            # GPT Korrektur: Globaler Elitismus schuetzt den besten Agenten der
            # Generation vor Verlust durch Crossover, Mutation oder kleine Spezies.
            elite = copy.deepcopy(global_elite)
            elite.genome_id = self.next_genome_id
            self.next_genome_id += 1
            next_generation[-1] = elite

        return next_generation[:self.pop_size]
