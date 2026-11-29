"""GPU inference. Imports heavy dependencies only when needed."""
import gc
import torch
from .config import MODELS
from .prompts import build_prompt


def load_model(config):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a CUDA GPU in Kaggle settings.')
    set_seed(config.seed)
    name = MODELS[config.model]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=config.revision, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(device_map={'': 0}, torch_dtype=torch.float16, revision=config.revision)
    if config.quantize:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
    return model, tokenizer


def generate_batch(model, tokenizer, statements, config):
    prompts = [tokenizer.apply_chat_template([{'role':'user','content':build_prompt(s, config.strategy)}], tokenize=False, add_generation_prompt=True) for s in statements]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=config.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    generated = output[:, inputs.input_ids.shape[1]:].cpu()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    results = []
    for row in generated:
        ids = row.tolist()
        stop = next((i for i, token in enumerate(ids) if token in eos), None)
        count = stop + 1 if stop is not None else len(ids)
        text = tokenizer.decode(ids[:count], skip_special_tokens=True)
        results.append({'raw_model_output':text, 'generated_tokens':count, 'hit_token_limit':stop is None and count >= config.max_new_tokens})
    return results


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
