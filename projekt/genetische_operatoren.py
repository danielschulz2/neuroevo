import random
import copy

# GPT Korrektur: Das Modul soll sowohl als Paket als auch direkt aus dem Ordner
# importierbar bleiben, damit Tests und IDE-Starts denselben Codepfad nutzen.
try:
    from .phaenotyp_netzwerkgen import *
except ImportError:
    from phaenotyp_netzwerkgen import *


class GeneticOperators:
    """
    Kapselt statische Methoden für die genetischen Operatoren des NEAT-Algorithmus.
    """

    @staticmethod
    def mutate_weights(
        genome: Genome,
        connection_mutation_rate: float = 0.10,
        perturb_sigma: float = 0.10,
        reset_rate: float = 0.02,
        reset_scale: float = 0.50,
        weight_limit: float = 3.0,
    ) -> int:
        """
        Mutiert einen kleinen Teil der aktiven Verbindungsgewichte.

        Der Rückgabewert entspricht der Anzahl tatsächlich mutierter Gene. Die
        getrennte Genome-Mutationsrate wird vom PopulationManager angewendet.
        """
        for probability, name in (
            (connection_mutation_rate, "connection_mutation_rate"),
            (reset_rate, "reset_rate"),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} muss zwischen 0 und 1 liegen.")

        if perturb_sigma < 0.0:
            raise ValueError("perturb_sigma darf nicht negativ sein.")
        if reset_scale < 0.0:
            raise ValueError("reset_scale darf nicht negativ sein.")
        if weight_limit <= 0.0:
            raise ValueError("weight_limit muss positiv sein.")

        mutated_connections = 0

        for conn in genome.connections.values():
            # Überarbeitung von Zanas stand: Eine ausgelöste Gewichtsmutation darf
            # nicht mehr automatisch alle 100+ Kanten des Walkers verändern.
            if not conn.enabled or random.random() >= connection_mutation_rate:
                continue

            if random.random() < reset_rate:
                conn.weight = random.uniform(-reset_scale, reset_scale)
            else:
                # Kleine Gauß-Schritte erlauben lokale Verfeinerung eines Gangs.
                conn.weight += random.gauss(0.0, perturb_sigma)

            conn.weight = max(-weight_limit, min(weight_limit, conn.weight))
            mutated_connections += 1

        return mutated_connections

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
    def mutate_add_connection(
        genome: Genome,
        innovation_tracker: InnovationTracker,
        weight_scale: float = 0.50,
    ) -> bool:
        """
        Fügt eine neue Verbindung hinzu, sofern diese gültig ist und keine Zyklen erzeugt.
        """
        if weight_scale < 0.0:
            raise ValueError("weight_scale darf nicht negativ sein.")

        node_ids = list(genome.nodes.keys())
        if len(node_ids) < 2:
            return False

        existing_pairs = {(c.in_node, c.out_node) for c in genome.connections.values()}

        # GPT Korrektur: Ein einzelner Zufallsversuch scheitert bei groesseren Netzen
        # sehr oft an Duplikaten oder ungueltigen Kanten; mehrere Versuche machen die
        # Strukturmutation tatsaechlich wirksam.
        for _ in range(30):
            in_node = random.choice(node_ids)
            out_node = random.choice(node_ids)

            if genome.nodes[in_node].node_type.name == "OUTPUT":
                continue
            if genome.nodes[out_node].node_type.name == "INPUT":
                continue
            if (in_node, out_node) in existing_pairs:
                continue
            if GeneticOperators._creates_cycle(genome, in_node, out_node):
                continue

            innov_num = innovation_tracker.get_innovation_number(in_node, out_node)
            # Überarbeitung von Zanas stand: Neue Kanten starten klein, damit ein
            # einzelnes Strukturereignis die kontinuierliche Policy nicht sättigt.
            new_weight = random.uniform(-weight_scale, weight_scale)

            new_conn = ConnectionGene(in_node, out_node, new_weight, True, innov_num)
            genome.add_connection(new_conn)
            return True

        return False

    @staticmethod
    def mutate_reenable_connection(genome: Genome) -> bool:
        """Reaktiviert eine deaktivierte Kante, sofern dadurch kein Zyklus entsteht."""
        candidates = list(genome.connections.values())
        random.shuffle(candidates)

        for conn in candidates:
            if conn.enabled:
                continue
            if GeneticOperators._creates_cycle(genome, conn.in_node, conn.out_node):
                continue
            conn.enabled = True
            return True

        return False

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

        # GPT Korrektur: Dieselbe gesplittete Verbindung bekommt populationsweit
        # dieselbe neue Node-ID; das verbessert Speziation und Crossover.
        new_node_id = innovation_tracker.get_node_id_for_split(
            conn_to_split.innovation_num,
            max(genome.nodes.keys())
        )
        if new_node_id in genome.nodes:
            conn_to_split.enabled = True
            return False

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

        # Vererbung der Verbindungen zunächst nur planen. Aktive Gene des
        # fitteren Elternteils bilden bereits einen DAG und werden vor möglichen
        # Reaktivierungen in das Kind eingesetzt.
        planned_connections = []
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
                    # GPT Korrektur: Deaktivierte Gene sollen mit 25 % Chance wieder
                    # aktiv werden; vorher blieb ein geerbtes deaktiviertes Gen immer aus.
                    is_enabled = random.random() >= 0.75
            else:
                # Disjunkte / Überschüssige Gene: Übernahme vom fitteren Elternteil
                inherited_conn = better_conn
                is_enabled = better_conn.enabled

            planned_connections.append(
                (inherited_conn, is_enabled, better_conn.enabled)
            )

        def add_inherited_connection(inherited_conn, is_enabled):
            new_conn = ConnectionGene(
                inherited_conn.in_node,
                inherited_conn.out_node,
                inherited_conn.weight,
                is_enabled,
                inherited_conn.innovation_num
            )
            child.add_connection(new_conn)

        # Erst die aktiven Kernpfade des fitteren Elternteils. Ihre Teilmenge ist
        # unabhängig von der Innovations-/Dict-Reihenfolge garantiert azyklisch.
        for inherited_conn, is_enabled, enabled_in_better in planned_connections:
            if is_enabled and enabled_in_better:
                add_inherited_connection(inherited_conn, True)

        # Überarbeitung von Zanas stand: Nur reaktivierte Gene werden gegen den
        # vollständigen Kern-DAG geprüft. Bei einem Konflikt bleibt also die neue
        # Reaktivierung aus und nicht zufällig ein später iterierter Kernpfad.
        for inherited_conn, is_enabled, enabled_in_better in planned_connections:
            if not is_enabled or enabled_in_better:
                continue
            creates_cycle = GeneticOperators._creates_cycle(
                child,
                inherited_conn.in_node,
                inherited_conn.out_node,
            )
            add_inherited_connection(inherited_conn, not creates_cycle)

        # Deaktivierte Gene bleiben als historische Markierungen erhalten.
        for inherited_conn, is_enabled, enabled_in_better in planned_connections:
            if is_enabled:
                continue
            add_inherited_connection(inherited_conn, False)

        return child
