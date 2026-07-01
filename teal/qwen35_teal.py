import argparse
import csv
import os
import sys
import types
from copy import deepcopy

import pyarrow as pa
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

if not hasattr(pa, "PyExtensionType"):
    pa.PyExtensionType = pa.ExtensionType

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, "utils"))

from utils.data import get_dataset
from utils.eval_ppl import eval_ppl
from utils.utils import ActivationModule, Distribution, SparsifyFn, get_module_device
from utils.utils import resolve_runtime_device


QWEN35_PROJS = [
    "qkv",
    "delta_o",
    "z",
    "a",
    "b",
    "q",
    "k",
    "v",
    "o",
    "gate",
    "up",
    "down",
]

QWEN35_WEIGHTS = {
    "qkv": 1.0,
    "delta_o": 1.0,
    "z": 1.0,
    "a": 1.0,
    "b": 1.0,
    "q": 1.0,
    "k": 1 / 8,
    "v": 1 / 8,
    "o": 1.0,
    "gate": 3.5,
    "up": 3.5,
    "down": 3.5,
}


def get_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    return tokenizer


def get_text_model(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise AttributeError("Could not find Qwen3.5 text model layers.")


def get_text_layers(model):
    return get_text_model(model).layers


def _module_forward_with_teal(self, x, *args, **kwargs):
    if self.teal_grabbing_mode:
        self.teal_activation_module.grab_activations(x, "h1")
        return self.teal_forward_old(x, *args, **kwargs)

    x = self.teal_sparse_fn(x)
    return self.teal_forward_old(x, *args, **kwargs)


def _patch_projection(module, file_path, grabbing_mode=False):
    if hasattr(module, "teal_forward_old"):
        module.teal_grabbing_mode = grabbing_mode
        return module

    module.teal_forward_old = module.forward
    module.forward = types.MethodType(_module_forward_with_teal, module)
    module.teal_file_path = file_path
    module.teal_grabbing_mode = grabbing_mode
    module.teal_activation_module = ActivationModule(file_path)

    if not grabbing_mode:
        module.teal_distr = Distribution(file_path, hidden_type="h1")
        module.teal_sparse_fn = SparsifyFn(module.teal_distr).to(get_module_device(module))

    return module


def get_qwen35_projection_modules(layer):
    modules = {}

    if hasattr(layer, "linear_attn"):
        attn = layer.linear_attn
        if hasattr(attn, "in_proj_qkv"):
            modules["qkv"] = attn.in_proj_qkv
        if hasattr(attn, "out_proj"):
            modules["delta_o"] = attn.out_proj
        if hasattr(attn, "in_proj_z"):
            modules["z"] = attn.in_proj_z
        if hasattr(attn, "in_proj_a"):
            modules["a"] = attn.in_proj_a
        if hasattr(attn, "in_proj_b"):
            modules["b"] = attn.in_proj_b

    if hasattr(layer, "self_attn"):
        attn = layer.self_attn
        if hasattr(attn, "q_proj"):
            modules["q"] = attn.q_proj
        if hasattr(attn, "k_proj"):
            modules["k"] = attn.k_proj
        if hasattr(attn, "v_proj"):
            modules["v"] = attn.v_proj
        if hasattr(attn, "o_proj"):
            modules["o"] = attn.o_proj

    if hasattr(layer, "mlp"):
        mlp = layer.mlp
        if hasattr(mlp, "gate_proj"):
            modules["gate"] = mlp.gate_proj
        if hasattr(mlp, "up_proj"):
            modules["up"] = mlp.up_proj
        if hasattr(mlp, "down_proj"):
            modules["down"] = mlp.down_proj

    return modules


def patch_qwen35_layer(layer, path, grabbing_mode=False):
    layer.teal_path = path
    layer.teal_grabbing_mode = grabbing_mode
    os.makedirs(path, exist_ok=True)

    for proj, module in get_qwen35_projection_modules(layer).items():
        proj_path = os.path.join(path, proj)
        os.makedirs(proj_path, exist_ok=True)
        _patch_projection(module, proj_path, grabbing_mode=grabbing_mode)

    return layer


def patch_qwen35_model(model, histogram_path, grab_acts=False):
    for _, param in model.named_parameters():
        param.requires_grad = False

    os.makedirs(histogram_path, exist_ok=True)
    for layer_idx, layer in enumerate(get_text_layers(model)):
        patch_qwen35_layer(layer, os.path.join(histogram_path, f"layer-{layer_idx}"), grab_acts)

    if not grab_acts:
        reset_sparsities(model)

    return model


def get_qwen35_sparse_model(model_name, device="auto", histogram_path=None, grab_acts=False, **kwargs):
    assert histogram_path is not None, "histogram_path must be provided"

    model_kwargs = dict(trust_remote_code=True, **kwargs)
    if device == "auto" and torch.cuda.is_available():
        model_kwargs.setdefault("device_map", "auto")
    else:
        model_kwargs.setdefault("device_map", device)

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    return patch_qwen35_model(model, histogram_path, grab_acts=grab_acts)


def set_layer_sparsities(layer, sparsities):
    for proj, module in get_qwen35_projection_modules(layer).items():
        if proj in sparsities and hasattr(module, "teal_sparse_fn"):
            module.teal_sparse_fn.set_threshold(sparsities[proj])


def set_uniform_sparsity(model, sparsity):
    for layer in get_text_layers(model):
        set_layer_sparsities(layer, {proj: sparsity for proj in QWEN35_PROJS})


def reset_sparsities(model):
    set_uniform_sparsity(model, 0.0)


def set_apply_prefill(model, apply_prefill):
    for layer in get_text_layers(model):
        for module in get_qwen35_projection_modules(layer).values():
            if hasattr(module, "teal_sparse_fn"):
                module.teal_sparse_fn.apply_prefill = apply_prefill


def load_qwen35_greedy_sparsities(model, lookup_path, target_sparsity):
    for layer_idx, layer in enumerate(get_text_layers(model)):
        results_path = os.path.join(lookup_path, f"layer-{layer_idx}", "results.csv")
        sparsities = _read_layer_greedy_sparsities(results_path, target_sparsity)
        set_layer_sparsities(layer, sparsities)


def load_qwen35_global_sparsities(model, csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    layers = get_text_layers(model)
    if len(rows) != len(layers):
        raise ValueError(f"Expected {len(layers)} rows in {csv_path}, found {len(rows)}.")

    for row in rows:
        layer_idx = int(row["layer"])
        sparsities = {
            proj: float(row[proj])
            for proj in QWEN35_PROJS
            if proj in row and row[proj] != ""
        }
        set_layer_sparsities(layers[layer_idx], sparsities)


def _read_layer_greedy_sparsities(results_path, target_sparsity):
    import pandas as pd

    df = pd.read_csv(results_path)
    row = df.iloc[(df["Effective Sparsity"] - target_sparsity).abs().argsort()[:1]]
    return {proj: float(row[proj].values[0]) for proj in QWEN35_PROJS if proj in row.columns}


def weighted_sparsity(sparsities, weights):
    total_weight = sum(weights[proj] for proj in sparsities if proj in weights)
    weighted_sum = sum(value * weights[proj] for proj, value in sparsities.items() if proj in weights)
    return weighted_sum / total_weight


def make_qwen35_position_ids(input_ids):
    bsz, seq_len = input_ids.shape
    position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
    return position_ids.view(1, 1, -1).expand(3, bsz, -1)


def make_qwen35_layer_kwargs(text_model, hidden_states, input_ids, layer_idx, attention_mask=None):
    from transformers.models.qwen3_5.modeling_qwen3_5 import create_causal_mask

    position_ids = make_qwen35_position_ids(input_ids)
    position_embeddings = text_model.rotary_emb(hidden_states, position_ids)
    causal_mask = create_causal_mask(
        config=text_model.config,
        inputs_embeds=hidden_states,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=None,
    )
    linear_attn_mask = text_model._update_linear_attn_mask(attention_mask, None)
    layer_mask = linear_attn_mask if text_model.config.layer_types[layer_idx] == "linear_attention" else causal_mask

    return {
        "position_embeddings": position_embeddings,
        "attention_mask": layer_mask,
        "position_ids": None,
        "past_key_values": None,
        "use_cache": False,
    }


def layer_forward(layer, hidden_states, layer_kwargs=None):
    if layer_kwargs is None:
        layer_kwargs = {}

    with torch.no_grad():
        out = layer(hidden_states, **layer_kwargs)

    if isinstance(out, tuple):
        return out[0]
    return out


def calculate_activation_error(target_acts, new_activations, last_fraction=0.25):
    start_idx = int(new_activations.shape[1] * (1 - last_fraction))
    return torch.norm(target_acts[:, start_idx:] - new_activations[:, start_idx:], dim=1).mean()


def calculate_baseline_error(layer, input_acts, target_acts, baseline_sparsities, last_fraction, layer_kwargs):
    set_layer_sparsities(layer, baseline_sparsities)
    new_activations = layer_forward(layer, input_acts, layer_kwargs=layer_kwargs)
    return calculate_activation_error(target_acts, new_activations, last_fraction)


def prepare_qwen35_calibration_input_ids(tokenizer, args):
    dataset = get_dataset(args.dataset_name, args.dataset_subset, args.dataset_split, size=args.dataset_size)
    text = ""
    for sample in dataset:
        text += sample["text"] + "\n\n"

    encodings = tokenizer(
        text,
        truncation=True,
        return_tensors="pt",
        max_length=args.seq_len,
        return_overflowing_tokens=True,
        padding="max_length",
    )
    return encodings.input_ids[: args.batch_size, :]


def get_lm_head_model(model):
    if hasattr(model, "lm_head"):
        return model
    raise AttributeError("Could not find lm_head on Qwen3.5 causal LM model.")


def make_proxy_scorer(model, text_model, input_ids, target_acts, metric, last_fraction):
    if metric == "activation_l2":
        return None

    if input_ids is None:
        raise ValueError("input_ids are required for KL/loss proxy greedy scoring.")

    device = target_acts.device
    lm_model = get_lm_head_model(model)
    lm_model.lm_head.to(device)
    if not hasattr(text_model, "norm"):
        raise AttributeError("Could not find final norm on Qwen3.5 text model.")
    text_model.norm.to(device)

    input_ids = input_ids.to(device)
    start_idx = int(target_acts.shape[1] * (1 - last_fraction))
    start_idx = max(0, min(start_idx, target_acts.shape[1] - 1))

    with torch.no_grad():
        target_logits = lm_model.lm_head(text_model.norm(target_acts[:, start_idx:])).float()
        target_log_probs = F.log_softmax(target_logits, dim=-1)
        target_probs = target_log_probs.exp()

    labels = input_ids[:, start_idx + 1 :].contiguous()

    def score(new_activations):
        logits = lm_model.lm_head(text_model.norm(new_activations[:, start_idx:])).float()
        if metric == "kl_proxy":
            log_probs = F.log_softmax(logits, dim=-1)
            return F.kl_div(log_probs, target_probs, reduction="batchmean")
        if metric == "loss_proxy":
            loss_logits = logits[:, :-1].contiguous()
            return F.cross_entropy(loss_logits.view(-1, loss_logits.size(-1)), labels.view(-1), reduction="mean")
        raise ValueError(f"Unsupported greedy metric: {metric}")

    return score


def score_layer_candidate(layer, input_acts, target_acts, last_fraction, layer_kwargs, proxy_scorer):
    new_activations = layer_forward(layer, input_acts, layer_kwargs=layer_kwargs)
    if proxy_scorer is not None:
        return proxy_scorer(new_activations)
    return calculate_activation_error(target_acts, new_activations, last_fraction)


def calculate_baseline_score(
    layer,
    input_acts,
    target_acts,
    baseline_sparsities,
    last_fraction,
    layer_kwargs,
    proxy_scorer,
):
    set_layer_sparsities(layer, baseline_sparsities)
    return score_layer_candidate(layer, input_acts, target_acts, last_fraction, layer_kwargs, proxy_scorer)


def process_layer(
    layer,
    layer_idx,
    target_sparsity,
    base_step_size,
    last_fraction,
    teal_path,
    greedy_metric="activation_l2",
    lookup_subdir="lookup",
    input_ids=None,
    model=None,
    text_model=None,
    layer_kwargs=None,
):
    histogram_path = os.path.join(teal_path, "histograms")
    activations_path = os.path.join(teal_path, "activations", f"act_{layer_idx}.pt")
    output_path = os.path.join(teal_path, lookup_subdir, f"layer-{layer_idx}", "results.csv")

    device = resolve_runtime_device()
    if device != "cuda":
        raise RuntimeError("Qwen3.5 TEAL greedy optimization requires CUDA.")

    input_acts = torch.load(activations_path, map_location="cpu").to(device)
    layer = layer.to(device)
    patch_qwen35_layer(layer, os.path.join(histogram_path, f"layer-{layer_idx}"), grabbing_mode=False)
    if layer_kwargs is None:
        if text_model is None:
            raise ValueError("text_model is required when layer_kwargs is not provided.")
        text_model.rotary_emb.to(device)
        fake_input_ids = torch.zeros(input_acts.shape[:2], dtype=torch.long, device=device)
        layer_kwargs = make_qwen35_layer_kwargs(text_model, input_acts, fake_input_ids, layer_idx)

    projs = list(get_qwen35_projection_modules(layer).keys())
    weights = {proj: QWEN35_WEIGHTS[proj] for proj in projs}
    sparsities = {proj: 0.0 for proj in projs}
    set_layer_sparsities(layer, sparsities)
    target_acts = layer_forward(layer, input_acts, layer_kwargs=layer_kwargs)
    proxy_scorer = make_proxy_scorer(model, text_model, input_ids, target_acts, greedy_metric, last_fraction)

    step_sizes = {proj: base_step_size * (1 / weights[proj]) for proj in projs}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as csvfile:
        csvwriter = csv.writer(csvfile)
        score_name = {
            "activation_l2": "Activation Error",
            "kl_proxy": "KL Proxy",
            "loss_proxy": "Loss Proxy",
        }[greedy_metric]
        csvwriter.writerow(["Effective Sparsity", score_name, "Baseline " + score_name] + projs)

        while weighted_sparsity(sparsities, weights) < target_sparsity:
            best_error = float("inf")
            best_proj = None

            for proj in projs:
                temp_sparsities = deepcopy(sparsities)
                if temp_sparsities[proj] >= 1:
                    continue

                temp_sparsities[proj] = min(1.0, temp_sparsities[proj] + step_sizes[proj])
                set_layer_sparsities(layer, temp_sparsities)
                error = score_layer_candidate(
                    layer, input_acts, target_acts, last_fraction, layer_kwargs, proxy_scorer
                )

                if error < best_error:
                    best_error = error
                    best_proj = proj

            if best_proj is None:
                break

            sparsities[best_proj] = min(1.0, sparsities[best_proj] + step_sizes[best_proj])
            set_layer_sparsities(layer, sparsities)

            effective_sparsity = weighted_sparsity(sparsities, weights)
            baseline_sparsities = {proj: effective_sparsity for proj in projs}
            baseline_error = calculate_baseline_score(
                layer,
                input_acts,
                target_acts,
                baseline_sparsities,
                last_fraction,
                layer_kwargs,
                proxy_scorer,
            )

            row = [effective_sparsity, best_error.item(), baseline_error.item()] + [sparsities[proj] for proj in projs]
            csvwriter.writerow(row)
            csvfile.flush()

            print(
                f"Updated layer {layer_idx}: Effective Sparsity: {effective_sparsity:.4f}, "
                f"{score_name}: {best_error:.4f}, Baseline {score_name}: {baseline_error:.4f}"
            )

    layer.to("cpu")
    return sparsities


def grab_acts(args):
    tokenizer = get_tokenizer(args.model_name)
    model = get_qwen35_sparse_model(
        args.model_name,
        device=args.device,
        histogram_path=os.path.join(args.output_path, "histograms"),
        grab_acts=True,
        torch_dtype=getattr(torch, args.torch_dtype),
    )

    runtime_device = resolve_runtime_device()
    if runtime_device != "cuda":
        raise RuntimeError("Qwen3.5 TEAL activation collection requires CUDA.")

    dataset = get_dataset(args.dataset_name, args.dataset_subset, args.dataset_split, size=args.dataset_size)
    text = ""
    for sample in dataset:
        text += sample["text"] + "\n\n"

    encodings = tokenizer(
        text,
        truncation=True,
        return_tensors="pt",
        max_length=args.seq_len,
        return_overflowing_tokens=True,
        padding="max_length",
    )
    input_ids = encodings.input_ids[: args.batch_size, :].to(device=runtime_device)

    os.makedirs(os.path.join(args.output_path, "activations"), exist_ok=True)
    text_model = get_text_model(model)
    hidden_states = text_model.embed_tokens(input_ids)

    for layer_idx, layer in enumerate(text_model.layers):
        torch.save(hidden_states, os.path.join(args.output_path, "activations", f"act_{layer_idx}.pt"))
        layer_kwargs = make_qwen35_layer_kwargs(text_model, hidden_states, input_ids, layer_idx)
        hidden_states = layer(hidden_states, **layer_kwargs)

        for proj, module in get_qwen35_projection_modules(layer).items():
            if hasattr(module, "teal_activation_module"):
                module.teal_activation_module.find_histogram()
                module.teal_activation_module.save_histogram()
                module.teal_activation_module.activations = {}


def greedyopt(args):
    tokenizer = get_tokenizer(args.model_name)
    model = get_qwen35_sparse_model(
        args.model_name,
        device="cpu",
        histogram_path=os.path.join(args.teal_path, "histograms"),
        torch_dtype=getattr(torch, args.torch_dtype),
    )

    lookup_subdir = args.lookup_subdir
    if lookup_subdir is None:
        lookup_subdir = "lookup" if args.greedy_metric == "activation_l2" else f"lookup_{args.greedy_metric}"

    input_ids = None
    if args.greedy_metric != "activation_l2":
        input_ids = prepare_qwen35_calibration_input_ids(tokenizer, args)

    os.makedirs(os.path.join(args.teal_path, lookup_subdir), exist_ok=True)
    text_model = get_text_model(model)

    for layer_idx, layer in enumerate(get_text_layers(model)):
        print(f"Processing layer {layer_idx}")
        process_layer(
            layer,
            layer_idx,
            args.target_sparsity,
            args.base_step_size,
            args.last_fraction,
            args.teal_path,
            greedy_metric=args.greedy_metric,
            lookup_subdir=lookup_subdir,
            input_ids=input_ids,
            model=model,
            text_model=text_model,
        )


def ppl_test(args):
    runtime_device = resolve_runtime_device()
    if runtime_device != "cuda":
        raise RuntimeError("Qwen3.5 TEAL PPL evaluation requires CUDA.")

    tokenizer = get_tokenizer(args.model_name)
    model = get_qwen35_sparse_model(
        args.model_name,
        device=args.device,
        histogram_path=os.path.join(args.teal_path, "histograms"),
        torch_dtype=getattr(torch, args.torch_dtype),
    )

    dataset = get_dataset(args.dataset_name, args.dataset_subset, args.dataset_split, size=args.dataset_size)

    print("Evaluating dense PPL")
    print("=" * 40)
    reset_sparsities(model)
    dense_ppl = eval_ppl(model, tokenizer, device=runtime_device, dataset=dataset, debug=False)
    print(f"PPL: {dense_ppl}")

    print("Evaluating sparse PPL at sparsity level: ", args.sparsity)
    print("=" * 40)
    if args.greedy_flag:
        print("Evaluating greedy PPL")
        load_qwen35_greedy_sparsities(model, os.path.join(args.teal_path, "lookup"), args.sparsity)
    else:
        print("Evaluating uniform PPL")
        set_uniform_sparsity(model, args.sparsity)

    sparse_ppl = eval_ppl(model, tokenizer, device=runtime_device, dataset=dataset, debug=False)
    print(f"PPL: {sparse_ppl}")


def build_parser():
    parser = argparse.ArgumentParser(description="TEAL activation sparsity adapter for Qwen3.5.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-27B")
    common.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    common.add_argument("--device", type=str, default="auto")

    grab = subparsers.add_parser("grab_acts", parents=[common])
    grab.add_argument("--output_path", type=str, required=True)
    grab.add_argument("--dataset_name", type=str, default="tatsu-lab/alpaca")
    grab.add_argument("--dataset_subset", type=str, default=None)
    grab.add_argument("--dataset_split", type=str, default="train")
    grab.add_argument("--dataset_size", type=int, default=300)
    grab.add_argument("--batch_size", type=int, default=10)
    grab.add_argument("--seq_len", type=int, default=2048)

    greedy = subparsers.add_parser("greedyopt", parents=[common])
    greedy.add_argument("--teal_path", type=str, required=True)
    greedy.add_argument("--target_sparsity", type=float, default=0.9)
    greedy.add_argument("--base_step_size", type=float, default=0.05)
    greedy.add_argument("--last_fraction", type=float, default=0.25)
    greedy.add_argument(
        "--greedy_metric",
        type=str,
        default="activation_l2",
        choices=["activation_l2", "kl_proxy", "loss_proxy"],
    )
    greedy.add_argument("--lookup_subdir", type=str, default=None)
    greedy.add_argument("--dataset_name", type=str, default="Salesforce/wikitext")
    greedy.add_argument("--dataset_subset", type=str, default="wikitext-2-raw-v1")
    greedy.add_argument("--dataset_split", type=str, default="validation")
    greedy.add_argument("--dataset_size", type=int, default=128)
    greedy.add_argument("--batch_size", type=int, default=2)
    greedy.add_argument("--seq_len", type=int, default=2048)

    ppl = subparsers.add_parser("ppl_test", parents=[common])
    ppl.add_argument("--teal_path", type=str, required=True)
    ppl.add_argument("--greedy_flag", action="store_true")
    ppl.add_argument("--sparsity", type=float, default=0.5)
    ppl.add_argument("--dataset_name", type=str, default="tatsu-lab/alpaca")
    ppl.add_argument("--dataset_subset", type=str, default=None)
    ppl.add_argument("--dataset_split", type=str, default="train")
    ppl.add_argument("--dataset_size", type=int, default=250)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "grab_acts":
        grab_acts(args)
    elif args.command == "greedyopt":
        greedyopt(args)
    elif args.command == "ppl_test":
        ppl_test(args)
