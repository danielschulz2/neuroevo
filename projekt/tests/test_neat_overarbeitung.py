import copy
import unittest
from unittest import mock

from projekt.datenstrukturen_genotyp import (
    ConnectionGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeType,
)
from projekt.genetische_operatoren import GeneticOperators
from projekt.gym_umgebung import create_minimal_population
from projekt.main_bipedalwalker import (
    BIPEDAL_ADD_CONNECTION_RATE,
    BIPEDAL_ADD_NODE_RATE,
    BIPEDAL_CONFIRM_SEEDS,
    BIPEDAL_INITIAL_WEIGHT_SCALE,
    BIPEDAL_SCREEN_EPISODES,
    BIPEDAL_SCREEN_SEED_BASE,
    BIPEDAL_STRUCTURE_WARMUP_GENERATIONS,
    BIPEDAL_TEST_SEEDS,
    BIPEDAL_TRAIN_ANCHOR_SEEDS,
    BIPEDAL_TRAIN_ROTATING_SEED_BASE,
    BIPEDAL_VALIDATION_SEEDS,
    EliteRecord,
    evaluate_batch,
    genome_signature,
    select_unique_genomes,
    update_archive,
)
from projekt.phaenotyp_netzwerkgen import FeedForwardNetwork
from projekt.speziation_populationsverwaltung import (
    PopulationManager,
    allocate_offspring_counts,
)


def build_weight_genome(connection_count=3):
    genome = Genome(1)
    genome.add_node(NodeGene(0, NodeType.INPUT))
    for index in range(connection_count):
        output_id = index + 1
        genome.add_node(NodeGene(output_id, NodeType.OUTPUT))
        genome.add_connection(
            ConnectionGene(
                0,
                output_id,
                float(index),
                True,
                index + 1,
            )
        )
    return genome


class WeightMutationTests(unittest.TestCase):
    def test_zero_rate_keeps_all_weights_unchanged(self):
        genome = build_weight_genome()
        before = [conn.weight for conn in genome.connections.values()]

        changed = GeneticOperators.mutate_weights(
            genome,
            connection_mutation_rate=0.0,
        )

        self.assertEqual(changed, 0)
        self.assertEqual(
            before,
            [conn.weight for conn in genome.connections.values()],
        )

    def test_connection_gate_changes_only_selected_genes(self):
        genome = build_weight_genome()

        # Kante 1: Gate ja, Reset nein; Kante 2: Gate nein;
        # Kante 3: Gate ja, Reset nein.
        random_values = [0.05, 0.50, 0.50, 0.05, 0.50]
        with mock.patch(
            "projekt.genetische_operatoren.random.random",
            side_effect=random_values,
        ), mock.patch(
            "projekt.genetische_operatoren.random.gauss",
            side_effect=[0.1, -0.2],
        ):
            changed = GeneticOperators.mutate_weights(
                genome,
                connection_mutation_rate=0.10,
                reset_rate=0.10,
                weight_limit=3.0,
            )

        self.assertEqual(changed, 2)
        self.assertAlmostEqual(genome.connections[1].weight, 0.1)
        self.assertAlmostEqual(genome.connections[2].weight, 1.0)
        self.assertAlmostEqual(genome.connections[3].weight, 1.8)

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            GeneticOperators.mutate_weights(
                build_weight_genome(),
                connection_mutation_rate=1.1,
            )

    def test_reset_clipping_and_disabled_policy(self):
        reset_genome = build_weight_genome(connection_count=1)
        with mock.patch(
            "projekt.genetische_operatoren.random.random",
            side_effect=[0.0, 0.0],
        ), mock.patch(
            "projekt.genetische_operatoren.random.uniform",
            return_value=0.2,
        ):
            GeneticOperators.mutate_weights(
                reset_genome,
                connection_mutation_rate=1.0,
                reset_rate=1.0,
                reset_scale=0.2,
            )
        self.assertAlmostEqual(reset_genome.connections[1].weight, 0.2)

        clipped_genome = build_weight_genome(connection_count=1)
        clipped_genome.connections[1].weight = 2.9
        with mock.patch(
            "projekt.genetische_operatoren.random.random",
            side_effect=[0.0, 1.0],
        ), mock.patch(
            "projekt.genetische_operatoren.random.gauss",
            return_value=10.0,
        ):
            GeneticOperators.mutate_weights(
                clipped_genome,
                connection_mutation_rate=1.0,
                reset_rate=0.0,
                weight_limit=3.0,
            )
        self.assertEqual(clipped_genome.connections[1].weight, 3.0)

        disabled_genome = build_weight_genome(connection_count=1)
        disabled_genome.connections[1].enabled = False
        before = disabled_genome.connections[1].weight
        changed = GeneticOperators.mutate_weights(
            disabled_genome,
            connection_mutation_rate=1.0,
        )
        self.assertEqual(changed, 0)
        self.assertEqual(disabled_genome.connections[1].weight, before)


class InitializationTests(unittest.TestCase):
    def test_scaled_initial_weights_stay_inside_requested_range(self):
        population = create_minimal_population(
            5,
            input_size=24,
            output_size=4,
            innovation_tracker=InnovationTracker(),
            initial_weight_scale=0.2,
        )
        weights = [
            conn.weight
            for genome in population
            for conn in genome.connections.values()
        ]
        self.assertTrue(weights)
        self.assertTrue(all(-0.2 <= weight <= 0.2 for weight in weights))

    def test_bipedal_configuration_keeps_structure_mutation_slow(self):
        self.assertAlmostEqual(BIPEDAL_INITIAL_WEIGHT_SCALE, 0.2)
        self.assertGreaterEqual(BIPEDAL_STRUCTURE_WARMUP_GENERATIONS, 20)
        self.assertLessEqual(BIPEDAL_ADD_CONNECTION_RATE, 0.05)
        self.assertLessEqual(BIPEDAL_ADD_NODE_RATE, 0.01)

    def test_bipedal_seed_spaces_do_not_overlap(self):
        rotating = {
            BIPEDAL_TRAIN_ROTATING_SEED_BASE + generation
            for generation in range(300)
        }
        screen = {
            BIPEDAL_SCREEN_SEED_BASE
            + generation * BIPEDAL_SCREEN_EPISODES
            + episode
            for generation in range(300)
            for episode in range(BIPEDAL_SCREEN_EPISODES)
        }
        seed_spaces = [
            set(BIPEDAL_TRAIN_ANCHOR_SEEDS),
            rotating,
            screen,
            set(BIPEDAL_VALIDATION_SEEDS),
            set(BIPEDAL_CONFIRM_SEEDS),
            set(BIPEDAL_TEST_SEEDS),
        ]

        for first_index, first in enumerate(seed_spaces):
            for second in seed_spaces[first_index + 1:]:
                self.assertTrue(first.isdisjoint(second))

    def test_evaluate_batch_rejects_duplicate_genome_ids(self):
        genome = build_weight_genome()
        duplicate = copy.deepcopy(genome)
        with self.assertRaises(ValueError):
            evaluate_batch(
                executor=mock.Mock(),
                genomes=[genome, duplicate],
                episode_seeds=(1,),
            )


class OffspringAllocationTests(unittest.TestCase):
    def test_negative_allocation_is_exact_and_ordered(self):
        counts = allocate_offspring_counts(
            {1: -110.0, 2: -105.0, 3: -90.0},
            population_size=23,
        )
        self.assertEqual(sum(counts.values()), 23)
        self.assertGreaterEqual(counts[3], counts[2])
        self.assertGreaterEqual(counts[2], counts[1])
        self.assertTrue(all(count >= 1 for count in counts.values()))

    def test_allocation_is_translation_invariant(self):
        original = allocate_offspring_counts(
            {1: -110.0, 2: -100.0, 3: -90.0},
            population_size=31,
        )
        shifted = allocate_offspring_counts(
            {1: 890.0, 2: 900.0, 3: 910.0},
            population_size=31,
        )
        self.assertEqual(original, shifted)

    def test_equal_scores_are_balanced(self):
        counts = allocate_offspring_counts(
            {1: -100.0, 2: -100.0, 3: -100.0},
            population_size=10,
        )
        self.assertEqual(sum(counts.values()), 10)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


class StructureMutationTests(unittest.TestCase):
    def test_only_one_structural_operator_runs_per_child(self):
        manager = PopulationManager(pop_size=1)
        manager.weight_mutation_rate = 0.0
        manager.reenable_connection_rate = 0.0
        manager.add_node_rate = 0.10
        manager.add_connection_rate = 0.20
        child = build_weight_genome()

        with mock.patch(
            "projekt.speziation_populationsverwaltung.random.random",
            side_effect=[1.0, 1.0, 0.05],
        ), mock.patch.object(
            GeneticOperators,
            "mutate_add_node",
        ) as add_node, mock.patch.object(
            GeneticOperators,
            "mutate_add_connection",
        ) as add_connection:
            manager._mutate_child(child, InnovationTracker())

        add_node.assert_called_once()
        add_connection.assert_not_called()

        with mock.patch(
            "projekt.speziation_populationsverwaltung.random.random",
            side_effect=[1.0, 1.0, 0.20],
        ), mock.patch.object(
            GeneticOperators,
            "mutate_add_node",
        ) as add_node, mock.patch.object(
            GeneticOperators,
            "mutate_add_connection",
        ) as add_connection:
            manager._mutate_child(child, InnovationTracker())

        add_node.assert_not_called()
        add_connection.assert_called_once()


class ElitismTests(unittest.TestCase):
    def test_passed_elite_survives_reproduction_bit_exact(self):
        tracker = InnovationTracker()
        population = create_minimal_population(
            6,
            input_size=2,
            output_size=1,
            innovation_tracker=tracker,
            initial_weight_scale=0.2,
        )
        manager = PopulationManager(pop_size=6)
        manager.speciate(population)
        scores = {}
        for index, genome in enumerate(population):
            scores[genome.genome_id] = -10.0 + index
        for species in manager.species:
            for member in species.members:
                species.fitness_scores[member.genome_id] = scores[member.genome_id]
        manager.adjust_fitness()

        manager.weight_mutation_rate = 1.0
        manager.connection_weight_mutation_rate = 1.0
        manager.add_connection_rate = 0.0
        manager.add_node_rate = 0.0
        manager.reenable_connection_rate = 0.0
        elite_signature = genome_signature(population[-1])

        next_generation = manager.reproduce(
            tracker,
            global_elites=[population[-1]],
            stagnation_scores=scores,
        )

        self.assertEqual(len(next_generation), 6)
        self.assertEqual(
            len({genome.genome_id for genome in next_generation}),
            6,
        )
        self.assertIn(
            elite_signature,
            [genome_signature(genome) for genome in next_generation],
        )

    def test_archive_deepcopies_and_deduplicates(self):
        genome = build_weight_genome()
        record = EliteRecord(
            genome=genome,
            score=10.0,
            minimum=5.0,
            standard_deviation=1.0,
            generation=2,
            source="test",
        )
        archive = update_archive([], [record, copy.deepcopy(record)])
        genome.connections[1].weight = 999.0

        self.assertEqual(len(archive), 1)
        self.assertNotEqual(archive[0].genome.connections[1].weight, 999.0)

    def test_pending_archive_keeps_champion_until_later_flush(self):
        early = EliteRecord(
            genome=build_weight_genome(),
            score=20.0,
            minimum=10.0,
            standard_deviation=2.0,
            generation=3,
            source="screen",
        )
        later_genome = build_weight_genome()
        later_genome.connections[1].weight = 0.25
        later = EliteRecord(
            genome=later_genome,
            score=5.0,
            minimum=0.0,
            standard_deviation=1.0,
            generation=9,
            source="screen",
        )

        pending = update_archive([], [early], max_size=3)
        pending = update_archive(pending, [later], max_size=3)

        self.assertEqual(pending[0].generation, 3)
        self.assertEqual(pending[0].score, 20.0)

    def test_duplicate_first_elite_is_backfilled(self):
        first = build_weight_genome()
        duplicate = copy.deepcopy(first)
        third = build_weight_genome()
        third.connections[1].weight = 0.25

        selected = select_unique_genomes(
            [first, duplicate, third],
            limit=2,
        )

        self.assertEqual(len(selected), 2)
        self.assertEqual(genome_signature(selected[0]), genome_signature(first))
        self.assertEqual(genome_signature(selected[1]), genome_signature(third))


class CycleSafetyTests(unittest.TestCase):
    @staticmethod
    def build_opposite_edge_parents():
        parent1 = Genome(1)
        parent2 = Genome(2)
        for parent in (parent1, parent2):
            parent.add_node(NodeGene(1, NodeType.HIDDEN))
            parent.add_node(NodeGene(2, NodeType.HIDDEN))

        parent1.add_connection(ConnectionGene(1, 2, 0.5, True, 1))
        parent1.add_connection(ConnectionGene(2, 1, 0.5, False, 2))
        parent2.add_connection(ConnectionGene(1, 2, 0.5, False, 1))
        parent2.add_connection(ConnectionGene(2, 1, 0.5, True, 2))
        return parent1, parent2

    def test_crossover_does_not_reactivate_a_cycle(self):
        parent1, parent2 = self.build_opposite_edge_parents()

        # 0.9 wählt jeweils parent2 und versucht deaktivierte Gene zu aktivieren.
        with mock.patch(
            "projekt.genetische_operatoren.random.random",
            return_value=0.9,
        ):
            child = GeneticOperators.crossover(
                parent1,
                parent2,
                fitness1=2.0,
                fitness2=1.0,
                child_id=3,
            )

        enabled_pairs = {
            (conn.in_node, conn.out_node)
            for conn in child.connections.values()
            if conn.enabled
        }
        self.assertFalse(
            {(1, 2), (2, 1)}.issubset(enabled_pairs)
        )
        self.assertIn((1, 2), enabled_pairs)
        self.assertNotIn((2, 1), enabled_pairs)

    def test_cycle_resolution_preserves_fitter_core_in_reverse_order(self):
        parent1, parent2 = self.build_opposite_edge_parents()
        parent1.connections = dict(reversed(parent1.connections.items()))
        parent2.connections = dict(reversed(parent2.connections.items()))

        with mock.patch(
            "projekt.genetische_operatoren.random.random",
            return_value=0.9,
        ):
            child = GeneticOperators.crossover(
                parent1,
                parent2,
                fitness1=2.0,
                fitness2=1.0,
                child_id=3,
            )

        enabled_pairs = {
            (conn.in_node, conn.out_node)
            for conn in child.connections.values()
            if conn.enabled
        }
        self.assertIn((1, 2), enabled_pairs)
        self.assertNotIn((2, 1), enabled_pairs)

    def test_phenotype_rejects_a_cyclic_genome(self):
        genome = Genome(1)
        genome.add_node(NodeGene(0, NodeType.INPUT))
        genome.add_node(NodeGene(1, NodeType.HIDDEN))
        genome.add_node(NodeGene(2, NodeType.OUTPUT))
        genome.add_connection(ConnectionGene(0, 1, 1.0, True, 1))
        genome.add_connection(ConnectionGene(1, 2, 1.0, True, 2))
        genome.add_connection(ConnectionGene(2, 1, 1.0, True, 3))

        with self.assertRaises(ValueError):
            FeedForwardNetwork(genome)


if __name__ == "__main__":
    unittest.main()
