import random

import gymnasium as gym
import numpy as np
from typing import List

# GPT Korrektur: Import-Fallback haelt Paketstart und direkten Skriptstart kompatibel.
try:
    from .datenstrukturen_genotyp import *
    from .phaenotyp_netzwerkgen import FeedForwardNetwork
except ImportError:
    from datenstrukturen_genotyp import *
    from phaenotyp_netzwerkgen import FeedForwardNetwork


class EnvironmentEvaluator:
    """
    Kapselt die Ausführung der Gymnasium-Umgebungen zur Fitness-Evaluation der Genome.
    """

    def __init__(self, env_name: str, render_mode: str = None):
        self.env_name = env_name
        self.env = gym.make(env_name, render_mode=render_mode)

        # Bestimmung der Aktionsraum-Eigenschaften
        self.is_discrete = isinstance(self.env.action_space, gym.spaces.Discrete)

        if self.is_discrete:
            self.action_dim = self.env.action_space.n
        else:
            self.action_dim = self.env.action_space.shape[0]
            self.action_low = self.env.action_space.low
            self.action_high = self.env.action_space.high

        self.obs_dim = self.env.observation_space.shape[0]

    def evaluate_genome(self, genome: Genome, max_steps: int = 500, seed: int = None) -> float:
        output_activation = "sigmoid" if self.is_discrete else "tanh"
        hidden_activation = "sigmoid" if self.is_discrete else "tanh"
        # Überarbeitung von Zanas stand: Kontinuierliche Policies nutzen auch in
        # Hidden-Knoten tanh; die steile 4.9-Sigmoid sättigte beim Walker zu früh.
        net = FeedForwardNetwork(
            genome,
            output_activation=output_activation,
            hidden_activation=hidden_activation,
        )
        # Ein optionaler Seed ermöglicht faire Vergleiche: Mehrere Genome
        # können auf denselben Startbedingungen bewertet werden.
        obs, info = self.env.reset(seed=seed)
        total_reward = 0.0

        for _ in range(max_steps):
            # Konstanter Bias-Wert (1.0) wird dem Input-Vektor vorangestellt
            net_input = [1.0] + obs.tolist()
            net_output = net.activate(net_input)

            action = self._map_action(net_output)

            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        return total_reward

    def _map_action(self, net_output: List[float]):
        if self.is_discrete:
            max_val = max(net_output)
            # Tie-Breaker-Logik bei identischen Output-Aktivierungen
            if net_output.count(max_val) > 1:
                import random
                return random.choice([i for i, x in enumerate(net_output) if x == max_val])
            return int(np.argmax(net_output))
        else:
            net_output = np.array(net_output)
            # GPT Korrektur: Bei kontinuierlichen Umgebungen liefert das Netzwerk tanh-Werte
            # in [-1, 1]; diese werden sauber auf den Gym-Action-Space skaliert.
            normalized_output = np.clip(net_output, -1.0, 1.0)
            scaled_action = self.action_low + ((normalized_output + 1.0) / 2.0 * (self.action_high - self.action_low))
            return scaled_action

    def close(self):
        self.env.close()


def create_minimal_population(
    pop_size: int,
    input_size: int,
    output_size: int,
    innovation_tracker: InnovationTracker,
    initial_weight_scale: float = 1.0,
) -> List[Genome]:
    if initial_weight_scale <= 0.0:
        raise ValueError("initial_weight_scale muss positiv sein.")

    population = []
    for i in range(pop_size):
        genome = Genome(i + 1)

        # Bias-Knoten (ID 0) hinzufügen
        genome.add_node(NodeGene(0, NodeType.INPUT))

        # Reguläre Input-Knoten (ID 1 bis input_size)
        for in_id in range(1, input_size + 1):
            genome.add_node(NodeGene(in_id, NodeType.INPUT))

        # Output-Knoten
        for out_id in range(input_size + 1, input_size + output_size + 1):
            genome.add_node(NodeGene(out_id, NodeType.OUTPUT))

        # Verbindungen initialisieren: Bias (0) und reguläre Inputs (1..input_size) an alle Outputs
        for in_id in range(0, input_size + 1):
            for out_id in range(input_size + 1, input_size + output_size + 1):
                innov_num = innovation_tracker.get_innovation_number(in_id, out_id)
                # Überarbeitung von Zanas stand: Der Wertebereich ist pro Experiment
                # konfigurierbar. BipedalWalker nutzt fan-in-skalierte Startgewichte,
                # damit die vier tanh-Motorausgänge nicht sofort bei +/-1 liegen.
                weight = random.uniform(-initial_weight_scale, initial_weight_scale)
                conn = ConnectionGene(in_id, out_id, weight, True, innov_num)
                genome.add_connection(conn)

        population.append(genome)
    return population
