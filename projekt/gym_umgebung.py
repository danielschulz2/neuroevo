import random

import gymnasium as gym
import numpy as np
from typing import Iterable, List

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
        # Bei diskreten Aktionen genuegen lineare Logits fuer argmax. Dadurch gehen
        # Ranginformationen nicht durch numerische Sigmoid-Saettigung verloren.
        output_activation = "identity" if self.is_discrete else "tanh"
        net = FeedForwardNetwork(genome, output_activation=output_activation)
        return self._evaluate_network(net, max_steps=max_steps, seed=seed)

    def evaluate_genome_on_seeds(self, genome: Genome, episode_seeds: Iterable[int],
                                 max_steps: int = 500) -> List[float]:
        """
        Bewertet ein Genom ueber mehrere Episoden und baut den unveraenderten
        Phaenotyp dabei nur einmal auf.
        """
        output_activation = "identity" if self.is_discrete else "tanh"
        net = FeedForwardNetwork(genome, output_activation=output_activation)
        return [
            self._evaluate_network(net, max_steps=max_steps, seed=seed)
            for seed in episode_seeds
        ]

    def _evaluate_network(self, net: FeedForwardNetwork, max_steps: int, seed: int = None) -> float:
        obs, info = self.env.reset(seed=seed)
        total_reward = 0.0

        for _ in range(max_steps):
            # Konstanter Bias-Wert (1.0) wird dem Input-Vektor vorangestellt
            # Die Normalisierung bleibt auf kontinuierliche Motorsteuerung beschraenkt.
            # LunarLander und CartPole hatten mit ihren rohen Beobachtungen bereits
            # einen bewaehrten Suchraum; lineare Output-Logits verhindern dort die
            # problematische Sigmoid-Saettigung auch ohne Eingriff in die Inputs.
            network_obs = self._normalize_observation(obs) if not self.is_discrete else np.asarray(obs)
            net_input = [1.0] + network_obs.tolist()
            net_output = net.activate(net_input)

            action = self._map_action(net_output)

            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        return total_reward

    def _normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Skaliert sinnvoll begrenzte Beobachtungen auf [-1, 1]. Praktisch
        unbeschraenkte Dimensionen (z. B. CartPole-Geschwindigkeiten) bleiben
        unveraendert, damit sehr grosse Platzhalter-Bounds sie nicht auf 0 druecken.
        """
        obs = np.asarray(obs, dtype=np.float64)
        low = np.asarray(self.env.observation_space.low, dtype=np.float64)
        high = np.asarray(self.env.observation_space.high, dtype=np.float64)
        width = high - low
        bounded = (
            np.isfinite(low)
            & np.isfinite(high)
            & (np.abs(low) < 1e6)
            & (np.abs(high) < 1e6)
            & (width > 1e-12)
        )

        normalized = obs.copy()
        normalized[bounded] = 2.0 * (obs[bounded] - low[bounded]) / width[bounded] - 1.0
        normalized[bounded] = np.clip(normalized[bounded], -1.0, 1.0)
        return normalized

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


def create_minimal_population(pop_size: int, input_size: int, output_size: int,
                              innovation_tracker: InnovationTracker) -> List[Genome]:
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
                weight = random.uniform(-1.0, 1.0)
                conn = ConnectionGene(in_id, out_id, weight, True, innov_num)
                genome.add_connection(conn)

        population.append(genome)
    return population
