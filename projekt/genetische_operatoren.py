import random
import copy
from phaenotyp_netzwerkgen import *


class GeneticOperators:
    """
    Kapselt statische Methoden für die genetischen Operatoren des NEAT-Algorithmus.
    """

    @staticmethod
    def mutate_weights(genome: Genome):
        """
        Mutation der Verbindungsgewichte.
        Jedes Gewicht hat eine Wahrscheinlichkeit von 90 % für eine uniforme Perturbation
        und 10 % für eine komplett neue zufällige Zuweisung.
        """
        for conn in genome.connections.values():
            if random.random() < 0.90:
                # Uniforme Perturbation (z.B. zwischen -2.0 und 2.0)
                perturbation = random.uniform(-2.0, 2.0)
                conn.weight += perturbation
            else:
                # Zuweisung eines neuen zufälligen Wertes
                conn.weight = random.uniform(-10.0, 10.0)

    @staticmethod
    def _creates_cycle(genome: Genome, in_node: int, out_node: int) -> bool:
        """
        Prüft mittels Tiefensuche (DFS), ob eine neue Verbindung einen Zyklus erzeugt.
        """
        if in_node == out_node:
            return True

        visited = set()
        stack = [out_node]

        while stack:
            current = stack.pop()
            if current == in_node:
                return True
            if current not in visited:
                visited.add(current)
                for conn in genome.connections.values():
                    if conn.enabled and conn.in_node == current:
                        stack.append(conn.out_node)
        return False

    @staticmethod
    def mutate_add_connection(genome: Genome, innovation_tracker: InnovationTracker) -> bool:
        """
        Fügt eine neue Verbindung hinzu, sofern diese gültig ist und keine Zyklen erzeugt.
        """
        node_ids = list(genome.nodes.keys())
        if len(node_ids) < 2:
            return False

        in_node = random.choice(node_ids)
        out_node = random.choice(node_ids)

        # Korrektur 1: Textueller Vergleich zur Vermeidung von Verbindungen zu Input-Knoten
        if genome.nodes[out_node].node_type.name == "INPUT":
            return False

        # Korrektur 2: Verhinderung von Zyklen zur Erhaltung der Feedforward-Architektur
        if GeneticOperators._creates_cycle(genome, in_node, out_node):
            return False

        # Überprüfung auf bereits existierende Verbindungen
        for conn in genome.connections.values():
            if conn.in_node == in_node and conn.out_node == out_node:
                return False

        innov_num = innovation_tracker.get_innovation_number(in_node, out_node)
        new_weight = random.uniform(-10.0, 10.0)

        new_conn = ConnectionGene(in_node, out_node, new_weight, True, innov_num)
        genome.add_connection(new_conn)
        return True

    @staticmethod
    def mutate_add_node(genome: Genome, innovation_tracker: InnovationTracker) -> bool:
        """
        Fügt einen neuen Knoten ein, indem eine existierende Verbindung aufgespalten wird.
        Die alte Verbindung wird deaktiviert.
        """
        active_connections = [c for c in genome.connections.values() if c.enabled]
        if not active_connections:
            return False

        # Selektion der aufzuspaltenden Verbindung
        conn_to_split = random.choice(active_connections)
        conn_to_split.enabled = False

        # Generierung des neuen Knotens
        new_node_id = max(genome.nodes.keys()) + 1
        new_node = NodeGene(new_node_id, NodeType.HIDDEN)
        genome.add_node(new_node)

        # Verbindung in den neuen Knoten (Gewicht 1.0)
        innov_num_in = innovation_tracker.get_innovation_number(conn_to_split.in_node, new_node_id)
        conn_in = ConnectionGene(conn_to_split.in_node, new_node_id, 1.0, True, innov_num_in)

        # Verbindung aus dem neuen Knoten (Gewicht der Ursprungsverbindung)
        innov_num_out = innovation_tracker.get_innovation_number(new_node_id, conn_to_split.out_node)
        conn_out = ConnectionGene(new_node_id, conn_to_split.out_node, conn_to_split.weight, True, innov_num_out)

        genome.add_connection(conn_in)
        genome.add_connection(conn_out)
        return True

    @staticmethod
    def crossover(parent1: Genome, parent2: Genome, fitness1: float, fitness2: float, child_id: int) -> Genome:
        """
        Rekombination zweier Genome anhand der Innovationsnummern.
        Disjunkte und überschüssige Gene werden vom fitteren Elternteil übernommen.
        """
        child = Genome(child_id)

        # Bestimmung des fitteren Elternteils
        if fitness1 > fitness2:
            better_parent, other_parent = parent1, parent2
        elif fitness2 > fitness1:
            better_parent, other_parent = parent2, parent1
        else:
            # Bei gleicher Fitness wird parent1 präferiert
            better_parent, other_parent = parent1, parent2

        # Vererbung der Knoten aus dem fitteren Elternteil
        for node_id, node in better_parent.nodes.items():
            child.add_node(NodeGene(node.node_id, node.node_type))

        # Vererbung der Verbindungen
        for innov_num, better_conn in better_parent.connections.items():
            if innov_num in other_parent.connections:
                # Matching Gene: Zufällige Übernahme von einem der Elternteile
                if random.random() < 0.5:
                    inherited_conn = better_conn
                else:
                    inherited_conn = other_parent.connections[innov_num]

                # 75% Wahrscheinlichkeit, dass die Verbindung deaktiviert bleibt,
                # falls sie in einem der Elternteile deaktiviert ist.
                is_enabled = inherited_conn.enabled
                if not better_conn.enabled or not other_parent.connections[innov_num].enabled:
                    if random.random() < 0.75:
                        is_enabled = False
            else:
                # Disjunkte / Überschüssige Gene: Übernahme vom fitteren Elternteil
                inherited_conn = better_conn
                is_enabled = better_conn.enabled

            # Instanziierung des neuen Gens für das Kindgenom
            new_conn = ConnectionGene(
                inherited_conn.in_node,
                inherited_conn.out_node,
                inherited_conn.weight,
                is_enabled,
                inherited_conn.innovation_num
            )
            child.add_connection(new_conn)

        return child
