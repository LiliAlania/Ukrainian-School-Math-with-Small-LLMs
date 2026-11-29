# Baseline modules

Copy `src/` and `tests/` into the repository root. Install pandas, torch (CUDA build), transformers (Gemma 3 support, >=4.50), accelerate, bitsandbytes. Use a compatible Kaggle GPU environment and accept the Gemma license on Hugging Face; authenticate using a secret if required. Do not commit tokens.

From the repository root:

```python
from dataclasses import replace
from src.config import ExperimentConfig
from src.data import load_splits
from src.inference import load_model, clear_gpu
from src.runner import run_experiment

train, validation = load_splits('/kaggle/input/YOUR_SPLIT_DATASET')
for name in ('gemma', 'mamaylm'):
    config = ExperimentConfig(model=name)
    model, tokenizer = load_model(config)
    for strategy in ('direct', 'cot'):
        result, metrics = run_experiment(model, tokenizer, validation,
            replace(config, strategy=strategy), '/kaggle/working/results/baseline')
        print(name, strategy, metrics)
    del model, tokenizer
    clear_gpu()
```

Start with a separate smoke-test output directory and a small subset, then run full validation. If outputs are empty/garbled, investigate FP16 instability before proceeding. GPU compatibility has not been tested. Reduce batch size if necessary, using a new output directory because resume checks configuration. Persist output checkpoints outside ephemeral Kaggle sessions to resume across sessions. Pin model revisions and package versions after verifying the environment.

Run CPU tests: `python -m unittest discover -s tests -v`.
