"""Resumable experiment runner using JSONL checkpoints."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
import pandas as pd
from .prompts import build_prompt
from .config import MODELS


def run_experiment(model, tokenizer, validation, config, output_dir):
    from .inference import generate_batch
    from .evaluation import evaluate, grouped_accuracy, summary_metrics
    directory = Path(output_dir) / f'{config.model}_{config.strategy}'
    directory.mkdir(parents=True, exist_ok=True)
    # Only IDs and statements enter the inference loop.
    rows = validation[['id','statement']].to_dict('records')
    metadata = {'config':asdict(config), 'model_id':MODELS[config.model], 'model_commit':getattr(model.config, '_commit_hash', None), 'input_hash':hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(), 'prompt':build_prompt('{statement}',config.strategy)}
    meta_path = directory / 'config.json'
    checkpoint = directory / 'checkpoint.jsonl'
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != metadata:
            raise ValueError('Checkpoint configuration differs; use a new output directory')
    elif checkpoint.exists():
        raise ValueError('Checkpoint has no configuration')
    else:
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    records = []
    if checkpoint.exists():
        records = [json.loads(line) for line in checkpoint.read_text().splitlines() if line.strip()]
    done = {r['id'] for r in records}
    if len(done) != len(records) or not done <= {r['id'] for r in rows}:
        raise ValueError('Invalid checkpoint IDs')
    pending = [r for r in rows if r['id'] not in done]
    for start in range(0, len(pending), config.batch_size):
        batch = pending[start:start+config.batch_size]
        t = perf_counter()
        outputs = generate_batch(model, tokenizer, [r['statement'] for r in batch], config)
        elapsed = perf_counter()-t
        new = [dict(id=r['id'], seconds=elapsed/len(batch), **o) for r,o in zip(batch,outputs)]
        records.extend(new)
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
        temporary.replace(checkpoint)
        print(f'{len(records)}/{len(rows)}', end='\r')
    result = evaluate(pd.DataFrame(records), validation)
    result.to_csv(directory / 'predictions.csv', index=False)
    metrics = summary_metrics(result)
    metrics['inference_seconds'] = float(result.seconds.sum())
    (directory/'metrics.json').write_text(json.dumps(metrics, indent=2))
    for column in ('skill','answer_type','step_count'):
        if column in result:
            grouped_accuracy(result,column).to_csv(directory/f'accuracy_by_{column}.csv',index=False)
    result.loc[~result.is_correct].to_csv(directory/'errors.csv',index=False)
    return result, metrics
