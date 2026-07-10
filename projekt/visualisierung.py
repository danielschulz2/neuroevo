import matplotlib.pyplot as plt
import networkx as nx
from typing import Any, Dict, List

# GPT Korrektur: Einheitliche interne Imports machen die Visualisierung unabhaengig
# davon, ob das Projekt als Paket oder als Skriptordner gestartet wird.
try:
    from .datenstrukturen_genotyp import *
except ImportError:
    from datenstrukturen_genotyp import *


class NEATVisualizer:
    """
    Stellt Methoden zur grafischen Auswertung und Präsentation bereit.
    """

    @staticmethod
    def plot_genome(genome: Genome, title: str = "Genom-Topologie"):
        """
        Visualisiert die Struktur eines einzelnen Genoms mit networkx.
        """
        G = nx.DiGraph()
        pos = {}
        color_map = []

        # Korrigierter Vergleich über das .name-Attribut zur Vermeidung von Identitätskonflikten
        input_nodes = [n for n in genome.nodes.values() if n.node_type.name == "INPUT"]
        output_nodes = [n for n in genome.nodes.values() if n.node_type.name == "OUTPUT"]
        hidden_nodes = [n for n in genome.nodes.values() if n.node_type.name == "HIDDEN"]

        # Positionierung und Farbgebung nach Knotentyp
        for i, node in enumerate(input_nodes):
            G.add_node(node.node_id)
            pos[node.node_id] = (0, i)
            color_map.append('lightblue')

        for i, node in enumerate(output_nodes):
            G.add_node(node.node_id)
            pos[node.node_id] = (2, i)
            color_map.append('lightgreen')

        for i, node in enumerate(hidden_nodes):
            G.add_node(node.node_id)
            pos[node.node_id] = (1, i)
            color_map.append('lightgrey')

        # Hinzufügen der aktiven Verbindungen
        edges = []
        edge_colors = []
        for conn in genome.connections.values():
            if conn.enabled:
                G.add_edge(conn.in_node, conn.out_node, weight=conn.weight)
                edges.append((conn.in_node, conn.out_node))
                # Exzitatorische Verbindungen schwarz, inhibitorische rot
                edge_colors.append('black' if conn.weight > 0 else 'red')

        plt.figure(figsize=(8, 6))
        nx.draw(G, pos, with_labels=True, node_color=color_map, edge_color=edge_colors,
                node_size=600, arrows=True, font_size=10, font_weight='bold')
        plt.title(title)
        plt.show()

    @staticmethod
    def plot_metrics(history: Dict[str, List[Any]]):
        """
        Visualisiert die Entwicklung von Fitness, Speziation und Netzwerkkomplexität.
        """
        generations = range(len(history["max_fitness"]))
        fig, axs = plt.subplots(3, 1, figsize=(10, 12))

        # 1. Entwicklung der Fitness
        axs[0].plot(generations, history["max_fitness"], label="Max Fitness", color='blue')
        axs[0].plot(generations, history["avg_fitness"], label="Avg Fitness", color='orange')
        axs[0].set_title("Entwicklung der Fitness über Generationen")
        axs[0].set_ylabel("Fitness")
        axs[0].legend()
        axs[0].grid(True)

        # 2. Entwicklung der Spezies
        axs[1].plot(generations, history["num_species"], color='purple')
        axs[1].set_title("Anzahl der Spezies")
        axs[1].set_ylabel("Spezies")
        axs[1].grid(True)

        # 3. Entwicklung der Netzwerkkomplexität
        axs[2].plot(generations, history["best_genome_nodes"], label="Knoten", color='green')
        axs[2].plot(generations, history["best_genome_conns"], label="Verbindungen", color='red')
        axs[2].set_title("Komplexität des stärksten Genoms")
        axs[2].set_xlabel("Generation")
        axs[2].set_ylabel("Anzahl")
        axs[2].legend()
        axs[2].grid(True)

        plt.tight_layout()
        plt.show()
