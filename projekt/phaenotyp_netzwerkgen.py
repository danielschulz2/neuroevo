import math
from typing import List

# GPT Korrektur: Relative Imports funktionieren bei `python -m projekt...`;
# der Fallback erhaelt die Ausfuehrung einzelner Dateien aus dem Projektordner.
try:
    from .datenstrukturen_genotyp import *
except ImportError:
    from datenstrukturen_genotyp import *


def modified_sigmoid(x: float) -> float:
    """
    Modifizierte Sigmoid-Transferfunktion gemäß dem NEAT-Paper.
    Ermöglicht feinere Abstimmungen bei extremen Aktivierungen.
    """
    # Begrenzung des Inputs zur Vermeidung von Overflow-Fehlern in math.exp
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-4.9 * x))


class PhenotypeNode:
    """
    Speichert den aktuellen Aktivierungszustand sowie eine Liste der eingehenden Verbindungen (incoming_connections).
    Die Trennung vom NodeGene garantiert, dass evolutionäre Operationen den Ausführungszustand nicht korrumpieren.
    """

    def __init__(self, node_id: int, node_type: NodeType):
        self.node_id = node_id
        self.node_type = node_type
        self.incoming_connections = []  # Liste von Tuples: (source_node_id, weight)
        self.activation = 0.0


class FeedForwardNetwork:
    """
    Das ausführbare Phänotyp-Netzwerk, das aus einem Genom generiert wird.
    """

    def __init__(
        self,
        genome: Genome,
        output_activation: str = "sigmoid",
        hidden_activation: str = "sigmoid",
    ):
        self.nodes = {}
        self.input_nodes = []
        self.output_nodes = []
        self.evaluation_order = []
        self.output_activation = output_activation
        self.hidden_activation = hidden_activation

        valid_activations = {"sigmoid", "tanh"}
        if self.output_activation not in valid_activations:
            raise ValueError(f"Unbekannte Output-Aktivierung: {self.output_activation}")
        if self.hidden_activation not in valid_activations:
            raise ValueError(f"Unbekannte Hidden-Aktivierung: {self.hidden_activation}")

        self._build_network(genome)

    def _build_network(self, genome: Genome):
        for node_gene in genome.nodes.values():
            p_node = PhenotypeNode(node_gene.node_id, node_gene.node_type)
            self.nodes[node_gene.node_id] = p_node

            if node_gene.node_type.name == "INPUT":
                self.input_nodes.append(p_node)
            elif node_gene.node_type.name == "OUTPUT":
                self.output_nodes.append(p_node)

        # ZWINGEND ERFORDERLICH: Übernahme der aktivierten Verbindungen
        for conn_gene in genome.connections.values():
            if conn_gene.enabled:
                target_node = self.nodes[conn_gene.out_node]
                target_node.incoming_connections.append((conn_gene.in_node, conn_gene.weight))

        self._topological_sort()

    def _topological_sort(self):
        visited = set()
        visiting = set()

        def visit(node_id: int):
            if node_id in visiting:
                # Überarbeitung von Zanas stand: Ein zyklisches Crossover-Kind darf
                # nicht unbemerkt alte Aktivierungen als Pseudo-Rekurrenz verwenden.
                raise ValueError("Das Genom enthält einen Zyklus und ist nicht feed-forward.")
            if node_id in visited:
                return

            visiting.add(node_id)
            # Rekursiv alle Quellknoten besuchen
            for in_node_id, _ in self.nodes[node_id].incoming_connections:
                visit(in_node_id)
            visiting.remove(node_id)
            visited.add(node_id)
            self.evaluation_order.append(node_id)

        # Sortierung beginnend bei den Output-Knoten rückwärts durch das Netzwerk
        for out_node in self.output_nodes:
            visit(out_node.node_id)

    def activate(self, inputs: List[float]) -> List[float]:
        if len(inputs) != len(self.input_nodes):
            raise ValueError(f"Erwartet {len(self.input_nodes)} Inputs, aber {len(inputs)} erhalten.")

        for i, p_node in enumerate(self.input_nodes):
            p_node.activation = inputs[i]

        for node_id in self.evaluation_order:
            p_node = self.nodes[node_id]

            # Korrigierter Vergleich über .name
            if p_node.node_type.name == "INPUT":
                continue

            sum_input = 0.0
            for in_id, weight in p_node.incoming_connections:
                sum_input += self.nodes[in_id].activation * weight

            activation_name = (
                self.output_activation
                if p_node.node_type.name == "OUTPUT"
                else self.hidden_activation
            )

            if activation_name == "tanh":
                # Überarbeitung von Zanas stand: Beim kontinuierlichen Walker sind
                # auch Hidden-Aktivierungen nullzentriert und weniger stark gesättigt.
                p_node.activation = math.tanh(sum_input)
            else:
                p_node.activation = modified_sigmoid(sum_input)

        return [out_node.activation for out_node in self.output_nodes]
