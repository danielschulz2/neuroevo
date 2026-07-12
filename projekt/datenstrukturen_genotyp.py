from enum import Enum
from typing import Dict, Tuple


# Enumeration zur Typisierung der Knoten (Input, Hidden, Output)
class NodeType(Enum):
    INPUT = 1
    HIDDEN = 2
    OUTPUT = 3


class NodeGene:
    """
    Definiert einzelne Netzwerkknoten über eine eindeutige ID und einen Knotentyp.
    """

    def __init__(self, node_id: int, node_type: NodeType):
        self.node_id = node_id
        self.node_type = node_type

    def __repr__(self):
        return f"NodeGene(id={self.node_id}, type={self.node_type.name})"


class ConnectionGene:
    """
    Repräsentiert eine gerichtete Verbindung zwischen zwei Knoten.
    """

    def __init__(self, in_node: int, out_node: int, weight: float, enabled: bool, innovation_num: int):
        self.in_node = in_node
        self.out_node = out_node
        self.weight = weight
        self.enabled = enabled
        self.innovation_num = innovation_num

    def __repr__(self):
        return (f"ConnectionGene(in={self.in_node}, out={self.out_node}, "
                f"weight={self.weight:.4f}, enabled={self.enabled}, innov={self.innovation_num})")


 class InnovationTracker:
    """
    Verwaltet globale Innovationsnummern für strukturelle Mutationen.
    Garantiert identische Innovationsnummern für gleiche Mutationen.
    """

    def __init__(self):
        self.current_innovation = 0
        self.innovation_history: Dict[Tuple[int, int], int] = {}
        self.current_node_id = 0
        self.node_history: Dict[int, int] = {}

    def get_innovation_number(self, in_node: int, out_node: int) -> int:
        mutation_key = (in_node, out_node)
        if mutation_key in self.innovation_history:
            return self.innovation_history[mutation_key]

        self.current_innovation += 1
        self.innovation_history[mutation_key] = self.current_innovation
        return self.current_innovation

    def get_node_id_for_split(self, connection_innovation: int, highest_existing_node_id: int) -> int:
        """
        Liefert fuer das Aufspalten derselben Verbindung immer dieselbe Hidden-Node-ID.
        """
        # GPT Korrektur: NEAT braucht stabile Strukturinnovationen; sonst erkennen Crossover
        # und Speziation identische Hidden-Knoten aus parallelen Mutationen nicht wieder.
        self.current_node_id = max(self.current_node_id, highest_existing_node_id)

        if connection_innovation not in self.node_history:
            self.current_node_id += 1
            self.node_history[connection_innovation] = self.current_node_id

        return self.node_history[connection_innovation]


class Genome:
    """
    Kapselt die gesamte genetische Information eines Individuums.
    """

    def __init__(self, genome_id: int):
        self.genome_id = genome_id
        self.nodes: Dict[int, NodeGene] = {}
        self.connections: Dict[int, ConnectionGene] = {}

    def add_node(self, node: NodeGene):
        self.nodes[node.node_id] = node

    def add_connection(self, conn: ConnectionGene):
        self.connections[conn.innovation_num] = conn
