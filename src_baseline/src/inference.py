"""GPU inference with FP32 computation for stable Gemma 3 generation on T4."""
import gc
import os
import torch
from .config import MODELS
from .prompts import build_prompt


# Enable extra diagnostics for smoke tests with INFERENCE_DEBUG=1.
DEBUG = os.environ.get('INFERENCE_DEBUG', '0') == '1'


def load_model(config):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError('Enable a CUDA GPU in Kaggle or Colab settings.')

    set_seed(config.seed)
    name = MODELS[config.model]
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=config.revision, padding_side='left'
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Keep non-quantized layers in FP32 to avoid FP16 overflow on T4.
    kwargs = dict(
        device_map={'': 0},
        dtype=torch.float32,
        revision=config.revision,
        attn_implementation='eager',
    )
    if config.quantize:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )

    model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
    print(f'Loaded {config.model}: dtype={model.dtype}, 4-bit={config.quantize}, attention=eager')
    return model, tokenizer


def generate_batch(model, tokenizer, statements, config):
    if not statements:
        return []
    prompts = [
        tokenizer.apply_chat_template(
            [{'role': 'user', 'content': build_prompt(s, config.strategy)}],
            tokenize=False, add_generation_prompt=True,
        )
        for s in statements
    ]
    inputs = tokenizer(
        prompts, padding=True, add_special_tokens=False, return_tensors='pt'
    ).to(model.device)

    debug = os.environ.get('INFERENCE_DEBUG', '1' if DEBUG else '0') == '1'
    with torch.inference_mode():
        if debug:
            # Check next-token scores without retaining a KV cache.
            logits = model(**inputs, use_cache=False).logits[:, -1, :]
            nan = torch.isnan(logits).any().item()
            inf = torch.isinf(logits).any().item()
            print(f'Logits: NaN={nan}, Inf={inf}')
            if nan or inf:
                raise RuntimeError('Non-finite logits detected before generation.')
            del logits

        output = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = output[:, inputs.input_ids.shape[1]:].cpu()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    results = []
    empty_count = 0
    for row in generated:
        ids = row.tolist()
        stop = next((i for i, token in enumerate(ids) if token in eos), None)
        count = stop + 1 if stop is not None else len(ids)
        text = tokenizer.decode(ids[:count], skip_special_tokens=True)
        if not text.strip():
            empty_count += 1
            if debug and empty_count == 1:
                print('WARNING: Empty generation. First token IDs:', ids[:16])
                print('Raw decoded prefix:', repr(tokenizer.decode(ids[:16], skip_special_tokens=False)))
        results.append({
            'raw_model_output': text,
            'generated_tokens': count,
            'hit_token_limit': stop is None and count >= config.max_new_tokens,
        })

    if empty_count:
        print(f'WARNING: {empty_count}/{len(results)} empty generations in batch.')
    return results


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
