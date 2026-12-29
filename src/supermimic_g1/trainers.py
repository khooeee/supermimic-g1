"""The two ways to train a controller, by name."""

from supermimic_g1.ppo_trainer import PpoTrainer
from supermimic_g1.supermimic_trainer import SuperMimicTrainer

TRAINERS = {"supermimic": SuperMimicTrainer, "ppo": PpoTrainer}
