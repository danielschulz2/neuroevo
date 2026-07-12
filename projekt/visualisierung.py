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
        axs[0].plot(
            generations,
            history["max_fitness"],
            label="Train Max",
            color='blue',
            alpha=0.45,
        )
        axs[0].plot(generations, history["avg_fitness"], label="Avg Fitness", color='orange')

        # Überarbeitung von Zanas stand: Optionale robuste Reihen machen sichtbar,
        # ob nur ein Ausreißer oder der gesamte obere Populationsrand besser wird.
        optional_fitness_series = (
            ("median_fitness", "Median", "grey", "-"),
            ("top10_avg_fitness", "Top-10 Avg", "green", "-"),
            (
                "validation_mean",
                "Train-Champion Validation",
                "purple",
                "o",
            ),
            (
                "validation_best_so_far",
                "Validation-HOF Best-so-far",
                "black",
                "--",
            ),
            ("anchor_avg_fitness", "Anchor Avg", "teal", ":"),
            ("rotating_avg_fitness", "Rotating Avg", "navy", ":"),
        )
        for key, label, color, style in optional_fitness_series:
            values = history.get(key, [])
            if len(values) != len(history["max_fitness"]):
                continue
            if style == "o":
                axs[0].plot(
                    generations,
                    values,
                    label=label,
                    color=color,
                    marker="o",
                    linestyle="none",
                    markersize=4,
                )
            else:
                axs[0].plot(
                    generations,
                    values,
                    label=label,
                    color=color,
                    linestyle=style,
                )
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
        axs[2].plot(
            generations,
            history["best_genome_nodes"],
            label="Train-Champion Knoten",
            color='green',
        )
        axs[2].plot(
            generations,
            history["best_genome_conns"],
            label="Train-Champion aktive Verbindungen",
            color='red',
        )
        optional_complexity_series = (
            ("population_avg_nodes", "Pop Avg Knoten", "olive", "--"),
            (
                "population_avg_active_conns",
                "Pop Avg aktive Verbindungen",
                "darkred",
                "--",
            ),
            (
                "population_avg_total_conns",
                "Pop Avg Connection-Gene",
                "brown",
                ":",
            ),
            (
                "population_max_total_conns",
                "Pop Max Connection-Gene",
                "black",
                ":",
            ),
        )
        for key, label, color, style in optional_complexity_series:
            values = history.get(key, [])
            if len(values) == len(history["max_fitness"]):
                axs[2].plot(
                    generations,
                    values,
                    label=label,
                    color=color,
                    linestyle=style,
                )
        axs[2].set_title("Netzwerkkomplexität")
        axs[2].set_xlabel("Generation")
        axs[2].set_ylabel("Anzahl")
        axs[2].legend()
        axs[2].grid(True)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def _draw_genome_on_axis(ax, genome: Genome, title: str):
        """
        Zeichnet ein Genom auf eine vorhandene Matplotlib-Achse.
        Diese Hilfsmethode wird fuer Vergleiche mehrerer Genome verwendet.
        """
        graph = nx.DiGraph()

        input_nodes = sorted(
            [node for node in genome.nodes.values() if node.node_type.name == "INPUT"],
            key=lambda node: node.node_id,
        )
        hidden_nodes = sorted(
            [node for node in genome.nodes.values() if node.node_type.name == "HIDDEN"],
            key=lambda node: node.node_id,
        )
        output_nodes = sorted(
            [node for node in genome.nodes.values() if node.node_type.name == "OUTPUT"],
            key=lambda node: node.node_id,
        )

        positions = {}
        node_colors = []

        def add_layer(nodes, x_position, color):
            if not nodes:
                return

            center_offset = (len(nodes) - 1) / 2.0
            for index, node in enumerate(nodes):
                graph.add_node(node.node_id)
                positions[node.node_id] = (x_position, center_offset - index)
                node_colors.append(color)

        add_layer(input_nodes, 0.0, "lightblue")
        add_layer(hidden_nodes, 1.0, "lightgrey")
        add_layer(output_nodes, 2.0, "lightgreen")

        edge_colors = []
        edge_widths = []

        for connection in genome.connections.values():
            if connection.enabled:
                graph.add_edge(connection.in_node, connection.out_node)
                edge_colors.append("black" if connection.weight >= 0 else "red")
                edge_widths.append(min(4.0, 0.7 + abs(connection.weight) * 0.35))

        nx.draw(
            graph,
            positions,
            ax=ax,
            with_labels=True,
            node_color=node_colors,
            edge_color=edge_colors,
            width=edge_widths,
            node_size=500,
            arrows=True,
            font_size=8,
            font_weight="bold",
        )
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    @staticmethod
    def plot_species_fitness_distribution(species_list, max_species: int = 20):
        """
        Zeigt die Fitnessverteilung innerhalb verschiedener Spezies.

        Bei sehr vielen Spezies werden die Spezies mit der jeweils hoechsten
        Champion-Fitness ausgewaehlt, damit der Plot lesbar bleibt.
        """
        usable_species = [
            species
            for species in species_list
            if species.members and species.fitness_scores
        ]

        if not usable_species:
            print("Keine Spezies-Fitnessdaten fuer die Visualisierung vorhanden.")
            return

        usable_species.sort(
            key=lambda species: max(species.fitness_scores.values()),
            reverse=True,
        )
        selected_species = usable_species[:max_species]

        fitness_data = []
        labels = []
        for species in selected_species:
            values = [
                species.fitness_scores[member.genome_id]
                for member in species.members
                if member.genome_id in species.fitness_scores
            ]
            if values:
                fitness_data.append(values)
                labels.append(f"S{species.species_id}\n(n={len(values)})")

        if not fitness_data:
            print("Keine Fitnesswerte fuer den Speziesvergleich vorhanden.")
            return

        plt.figure(figsize=(max(10, len(fitness_data) * 0.65), 6))
        plt.boxplot(fitness_data, labels=labels, showmeans=True)
        plt.axhline(0.0, color="grey", linewidth=1, linestyle="--")
        plt.title("Fitnessverteilung innerhalb verschiedener Spezies")
        plt.xlabel("Spezies und Anzahl ihrer Genome")
        plt.ylabel("Raw Fitness")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_species_champions(species_list, max_species: int = 6):
        """
        Visualisiert die besten Genome mehrerer unterschiedlicher Spezies.
        """
        champions = []

        for species in species_list:
            valid_members = [
                member
                for member in species.members
                if member.genome_id in species.fitness_scores
            ]
            if not valid_members:
                continue

            champion = max(
                valid_members,
                key=lambda genome: species.fitness_scores[genome.genome_id],
            )
            champion_fitness = species.fitness_scores[champion.genome_id]
            champions.append((champion_fitness, species.species_id, champion))

        if not champions:
            print("Keine Spezies-Champions fuer die Visualisierung vorhanden.")
            return

        champions.sort(key=lambda item: item[0], reverse=True)
        champions = champions[:max_species]

        columns = min(3, len(champions))
        rows = (len(champions) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5 * rows))
        axes = [axes] if len(champions) == 1 else list(axes.flat)

        for axis, (fitness, species_id, genome) in zip(axes, champions):
            NEATVisualizer._draw_genome_on_axis(
                axis,
                genome,
                title=(
                    f"Champion Spezies {species_id}\n"
                    f"Genom {genome.genome_id} | Fitness {fitness:.2f}"
                ),
            )

        for axis in axes[len(champions):]:
            axis.axis("off")

        figure.suptitle(
            "Erfolgreiche Netzwerke aus verschiedenen Spezies",
            fontsize=15,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        plt.show()

    @staticmethod
    def plot_successful_and_unsuccessful_networks(
        species_list,
        examples_per_group: int = 3,
    ):
        """
        Vergleicht relativ erfolgreiche und relativ erfolglose Genome.

        Innerhalb jeder Gruppe werden nach Moeglichkeit unterschiedliche
        Spezies verwendet, damit nicht nur Varianten derselben Topologie
        dargestellt werden.
        """
        candidates = []

        for species in species_list:
            for genome in species.members:
                if genome.genome_id in species.fitness_scores:
                    candidates.append(
                        (
                            species.fitness_scores[genome.genome_id],
                            species.species_id,
                            genome,
                        )
                    )

        if not candidates:
            print("Keine Genome fuer den Erfolgsvergleich vorhanden.")
            return

        candidates.sort(key=lambda item: item[0], reverse=True)

        def choose_unique_species(ordered_candidates, count):
            selected = []
            used_species = set()

            for candidate in ordered_candidates:
                species_id = candidate[1]
                if species_id not in used_species:
                    selected.append(candidate)
                    used_species.add(species_id)
                if len(selected) == count:
                    break

            # Falls weniger Spezies existieren als gewuenschte Beispiele,
            # werden die verbleibenden Plaetze mit weiteren Genomen gefuellt.
            if len(selected) < count:
                selected_ids = {id(item[2]) for item in selected}
                for candidate in ordered_candidates:
                    if id(candidate[2]) not in selected_ids:
                        selected.append(candidate)
                        selected_ids.add(id(candidate[2]))
                    if len(selected) == count:
                        break

            return selected

        successful = choose_unique_species(candidates, examples_per_group)
        unsuccessful = choose_unique_species(
            list(reversed(candidates)),
            examples_per_group,
        )

        number_of_columns = max(len(successful), len(unsuccessful))
        figure, axes = plt.subplots(
            2,
            number_of_columns,
            figsize=(6 * number_of_columns, 10),
        )

        if number_of_columns == 1:
            axes = [[axes[0]], [axes[1]]]

        for column, (fitness, species_id, genome) in enumerate(successful):
            NEATVisualizer._draw_genome_on_axis(
                axes[0][column],
                genome,
                title=(
                    f"Relativ erfolgreich | S{species_id}\n"
                    f"Genom {genome.genome_id} | Fitness {fitness:.2f}"
                ),
            )

        for column, (fitness, species_id, genome) in enumerate(unsuccessful):
            NEATVisualizer._draw_genome_on_axis(
                axes[1][column],
                genome,
                title=(
                    f"Relativ erfolglos | S{species_id}\n"
                    f"Genom {genome.genome_id} | Fitness {fitness:.2f}"
                ),
            )

        for column in range(len(successful), number_of_columns):
            axes[0][column].axis("off")
        for column in range(len(unsuccessful), number_of_columns):
            axes[1][column].axis("off")

        figure.suptitle(
            "Beispiele erfolgreicher und erfolgloser Netzwerke",
            fontsize=15,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        plt.show()

    @staticmethod
    def plot_genetic_distance_matrix(
        species_list,
        population_manager,
        max_species: int = 15,
    ):
        """
        Zeigt die genetische NEAT-Kompatibilitaetsdistanz zwischen den
        Champions verschiedener Spezies als Heatmap.
        """
        champions = []

        for species in species_list:
            valid_members = [
                member
                for member in species.members
                if member.genome_id in species.fitness_scores
            ]
            if not valid_members:
                continue

            champion = max(
                valid_members,
                key=lambda genome: species.fitness_scores[genome.genome_id],
            )
            fitness = species.fitness_scores[champion.genome_id]
            champions.append((fitness, species.species_id, champion))

        if len(champions) < 2:
            print("Mindestens zwei Spezies werden fuer eine Distanzmatrix benoetigt.")
            return

        champions.sort(key=lambda item: item[0], reverse=True)
        champions = champions[:max_species]

        size = len(champions)
        distance_matrix = [
            [0.0 for _ in range(size)]
            for _ in range(size)
        ]

        for row in range(size):
            for column in range(row + 1, size):
                distance = population_manager.calculate_compatibility(
                    champions[row][2],
                    champions[column][2],
                )
                distance_matrix[row][column] = distance
                distance_matrix[column][row] = distance

        labels = [
            f"S{species_id}\nG{genome.genome_id}"
            for _, species_id, genome in champions
        ]

        figure, axis = plt.subplots(figsize=(9, 8))
        image = axis.imshow(distance_matrix, cmap="viridis")
        figure.colorbar(image, ax=axis, label="Genetische Distanz δ")

        axis.set_xticks(range(size))
        axis.set_yticks(range(size))
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.set_yticklabels(labels)
        axis.set_title(
            "Genetische Distanz zwischen Champions verschiedener Spezies"
        )

        # Bei kleinen Matrizen werden die Distanzwerte direkt eingetragen.
        if size <= 12:
            max_distance = max(max(row) for row in distance_matrix) or 1.0
            for row in range(size):
                for column in range(size):
                    value = distance_matrix[row][column]
                    text_color = "white" if value > max_distance / 2 else "black"
                    axis.text(
                        column,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=8,
                    )

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_genetic_distance_distribution(
        population,
        population_manager,
        max_pairs: int = 1500,
    ):
        """
        Vergleicht genetische Distanzen innerhalb derselben Spezies mit
        Distanzen zwischen unterschiedlichen Spezies.
        """
        import random

        genome_species = {}
        for species in population_manager.species:
            for member in species.members:
                genome_species[member.genome_id] = species.species_id

        valid_population = [
            genome
            for genome in population
            if genome.genome_id in genome_species
        ]

        all_pairs = [
            (valid_population[first], valid_population[second])
            for first in range(len(valid_population))
            for second in range(first + 1, len(valid_population))
        ]

        if not all_pairs:
            print("Zu wenige Genome fuer eine Distanzverteilung vorhanden.")
            return

        if len(all_pairs) > max_pairs:
            all_pairs = random.Random(42).sample(all_pairs, max_pairs)

        within_species = []
        between_species = []

        for genome_a, genome_b in all_pairs:
            distance = population_manager.calculate_compatibility(
                genome_a,
                genome_b,
            )

            if genome_species[genome_a.genome_id] == genome_species[genome_b.genome_id]:
                within_species.append(distance)
            else:
                between_species.append(distance)

        plt.figure(figsize=(10, 6))
        if within_species:
            plt.hist(
                within_species,
                bins=25,
                alpha=0.65,
                label="Innerhalb derselben Spezies",
            )
        if between_species:
            plt.hist(
                between_species,
                bins=25,
                alpha=0.65,
                label="Zwischen verschiedenen Spezies",
            )

        plt.axvline(
            population_manager.delta_t,
            color="black",
            linestyle="--",
            linewidth=2,
            label=f"Spezies-Schwelle δt = {population_manager.delta_t:.2f}",
        )
        plt.title("Verteilung der genetischen Distanz zwischen Genomen")
        plt.xlabel("Genetische Kompatibilitaetsdistanz δ")
        plt.ylabel("Anzahl untersuchter Genompaare")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()
