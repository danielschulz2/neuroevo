from genetische_operatoren import *
import copy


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

    def reproduce(self, innovation_tracker: InnovationTracker) -> List[Genome]:
        """
        Generiert die Folgegeneration durch Selektion, Crossover und Mutation.
        """
        next_generation = []
        total_adjusted_fitness = sum(sum(s.adjusted_fitness.values()) for s in self.species)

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

            if s.generations_without_improvement >= 15:
                continue  # Spezies reproduziert sich nicht weiter

            # Berechnung der Anzahl an Nachkommen für diese Spezies
            species_adj_fitness = sum(s.adjusted_fitness.values())
            if total_adjusted_fitness > 0:
                offspring_count = math.floor((species_adj_fitness / total_adjusted_fitness) * self.pop_size)
            else:
                offspring_count = 0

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
            survival_count = max(1, math.ceil(len(s.members) * 0.5))  # Top 20% reproduzieren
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
                if random.random() < 0.8:
                    GeneticOperators.mutate_weights(child)
                if random.random() < 0.5:
                    GeneticOperators.mutate_add_connection(child, innovation_tracker)
                if random.random() < 0.3:
                    GeneticOperators.mutate_add_node(child, innovation_tracker)

                next_generation.append(child)

        # Fehlende Individuen auffüllen (Rundungsverluste)
        while len(next_generation) < self.pop_size:
            # Notfall-Füller: Kopie des absolut besten Individuums oder Neugenerierung
            filler = copy.deepcopy(self.species[0].members[0])
            filler.genome_id = self.next_genome_id
            self.next_genome_id += 1
            next_generation.append(filler)

        return next_generation
