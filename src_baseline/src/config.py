from dataclasses import dataclass

MODELS = {
    'gemma': 'google/gemma-3-4b-it',
    'mamaylm': 'INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0',
}

@dataclass(frozen=True)
class ExperimentConfig:
    model: str = 'gemma'
    strategy: str = 'direct'
    seed: int = 42
    batch_size: int = 8
    max_new_tokens_direct: int = 64
    max_new_tokens_cot: int = 512
    quantize: bool = True
    revision: str = 'main'

    @property
    def max_new_tokens(self):
        return self.max_new_tokens_direct if self.strategy == 'direct' else self.max_new_tokens_cot
