#!/usr/bin/env python3
"""
Example model implementation for GPU inference game.
Shows how to implement the BaseInferenceClient.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
import argparse
from typing import Dict, List, Any, Optional
import torch

from huggingface_hub import hf_hub_download

from client import BaseInferenceClient, PendingRequest, InferenceResponse
from model.inference_model import MultiTowerModel, ModelConfig


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def print_nested_shapes(structure: Any, indent: int = 0, prefix: str = "", 
                        show_dtype: bool = True, show_device: bool = False) -> None:
    """
    Print the shape of a nested tree structure with tensor leaves.
    
    Args:
        structure: Nested structure (lists/tuples/dicts) with torch tensors at leaves
        indent: Current indentation level (used for recursion)
        prefix: Prefix string for the current line
        show_dtype: Whether to show tensor data types
        show_device: Whether to show tensor device (cpu/cuda)
    """
    indent_str = "  " * indent
    
    if isinstance(structure, torch.Tensor):
        # Terminal case: print tensor info
        info = f"Tensor{list(structure.shape)}"
        if show_dtype:
            info += f" ({structure.dtype})"
        if show_device:
            info += f" [{structure.device}]"
        print(f"{indent_str}{prefix}{info}")
        
    elif isinstance(structure, list):
        print(f"{indent_str}{prefix}List[{len(structure)}]:")
        for i, item in enumerate(structure):
            print_nested_shapes(item, indent + 1, f"[{i}] → ", show_dtype, show_device)
            
    elif isinstance(structure, tuple):
        print(f"{indent_str}{prefix}Tuple[{len(structure)}]:")
        for i, item in enumerate(structure):
            print_nested_shapes(item, indent + 1, f"({i}) → ", show_dtype, show_device)
            
    elif isinstance(structure, dict):
        print(f"{indent_str}{prefix}Dict[{len(structure)} keys]:")
        for key, value in structure.items():
            print_nested_shapes(value, indent + 1, f"'{key}' → ", show_dtype, show_device)
            
    else:
        # For other types, just print the type
        print(f"{indent_str}{prefix}{type(structure).__name__}")

def batch_concat_states(states: List[Any], use_cat: bool = True) -> Any:
    """
    Concatenate a list of states along a batch dimension.
    
    Each state is a nested structure of arbitrary depth with torch tensors at the leaves.
    The function recursively traverses the structure and either stacks or concatenates
    corresponding tensors along dimension 0.
    
    Args:
        states: List of states, where each state has the same nested structure
                with torch tensors at the leaves
        use_cat: If True, use torch.cat (for when tensors already have batch dim).
                If False, use torch.stack (adds new batch dim).
    
    Returns:
        A single state with the same structure, where each tensor is the batched
        concatenation of the corresponding tensors from all input states
    
    Examples:
        # Case 1: Tensors without batch dim [2048, 32] -> stack -> [3, 2048, 32]
        states = [state1, state2, state3]  # each has tensors [2048, 32]
        batched = batch_concat_states(states, use_cat=False)
        
        # Case 2: Tensors with batch dim [1, 2048, 32] -> cat -> [3, 2048, 32]
        states = [state1, state2, state3]  # each has tensors [1, 2048, 32]
        batched = batch_concat_states(states, use_cat=True)
    """
    if not states:
        raise ValueError("Cannot batch concatenate empty list of states")
    
    # Get the first state to determine structure
    first_state = states[0]
    
    # Base case: if we've reached a tensor
    if isinstance(first_state, torch.Tensor):
        if use_cat:
            # Concatenate along existing dimension 0
            return torch.cat(states, dim=0)
        else:
            # Stack along new dimension 0
            return torch.stack(states, dim=0)
    
    # Recursive case: if it's a list, recursively process each element
    elif isinstance(first_state, list):
        result = []
        for i in range(len(first_state)):
            # Gather the i-th element from each state
            elements = [state[i] for state in states]
            # Recursively batch concatenate these elements
            batched_element = batch_concat_states(elements, use_cat=use_cat)
            result.append(batched_element)
        return result
    
    # Handle tuple case similarly to list
    elif isinstance(first_state, tuple):
        result = []
        for i in range(len(first_state)):
            elements = [state[i] for state in states]
            batched_element = batch_concat_states(elements, use_cat=use_cat)
            result.append(batched_element)
        return tuple(result)
    
    # Handle dict case
    elif isinstance(first_state, dict):
        result = {}
        for key in first_state.keys():
            elements = [state[key] for state in states]
            batched_element = batch_concat_states(elements, use_cat=use_cat)
            result[key] = batched_element
        return result
    
    else:
        raise TypeError(f"Unsupported type in state structure: {type(first_state)}")


def unbatch_states(batched_state: Any, batch_size: Optional[int] = None, 
                  was_catted: bool = True) -> List[Any]:
    """
    Split a batched state back into individual states along the batch dimension.
    
    This is the EXACT INVERSE of batch_concat_states:
        unbatch_states(batch_concat_states(states, use_cat), was_catted=use_cat) == states
    
    Args:
        batched_state: A nested structure with batched tensors
        batch_size: Optional batch size. If None, inferred from first tensor found
        was_catted: If True, tensors should be split into chunks of size 1.
                   If False, tensors should be unbinded (dimension removed).
    
    Returns:
        List of individual states
    
    Examples:
        # Case 1: Unbind - removes dimension [3, 2048, 32] -> 3x [2048, 32]
        states = unbatch_states(batched, was_catted=False)
        
        # Case 2: Split - keeps dimension [3, 2048, 32] -> 3x [1, 2048, 32]  
        states = unbatch_states(batched, was_catted=True)
    """
    
    # Helper function to find the first tensor and get batch size
    def find_batch_size(structure):
        if isinstance(structure, torch.Tensor):
            return structure.shape[0]
        elif isinstance(structure, (list, tuple)):
            for item in structure:
                size = find_batch_size(item)
                if size is not None:
                    return size
        elif isinstance(structure, dict):
            for value in structure.values():
                size = find_batch_size(value)
                if size is not None:
                    return size
        return None
    
    # Infer batch size if not provided
    if batch_size is None:
        batch_size = find_batch_size(batched_state)
        if batch_size is None:
            raise ValueError("Could not infer batch size from structure")
    
    # Recursive function to split the structure
    def split_recursive(structure):
        if isinstance(structure, torch.Tensor):
            # Validate batch size
            if structure.shape[0] != batch_size:
                raise ValueError(f"Tensor batch size {structure.shape[0]} doesn't match expected {batch_size}")
            
            if was_catted:
                # Split into chunks of size 1 along dim 0, keeping the dimension
                chunks = torch.split(structure, 1, dim=0)
                return list(chunks)
            else:
                # Unbind removes the dimension entirely
                return list(torch.unbind(structure, dim=0))
        
        elif isinstance(structure, list):
            # Process each element and transpose the result
            split_elements = [split_recursive(item) for item in structure]
            # Transpose: from list of splits to split of lists
            return [list(items) for items in zip(*split_elements)]
        
        elif isinstance(structure, tuple):
            # Similar to list but maintain tuple type
            split_elements = [split_recursive(item) for item in structure]
            return [tuple(items) for items in zip(*split_elements)]
        
        elif isinstance(structure, dict):
            # Process each value and create new dicts
            split_values = {key: split_recursive(value) for key, value in structure.items()}
            # Transpose: from dict of splits to split of dicts
            return [{key: values[i] for key, values in split_values.items()} 
                    for i in range(batch_size)]
        
        else:
            raise TypeError(f"Unsupported type in structure: {type(structure)}")
    
    return split_recursive(batched_state)

class NnInferenceClient(BaseInferenceClient):
    def __init__(
        self,
        num_symbols: int,
        server_host: str = "localhost",
        server_port: int = 8080,
        device: str | None = None,
        token: str | None = None,
        batch_size_target: int = 32,
        batch_timeout_ms: float = 10.0,
        min_batch_wait_ms: float = 1.0,
    ):
        super().__init__(
            num_symbols, 
            server_host, 
            server_port,
            batch_size_target=batch_size_target,
            batch_timeout_ms=batch_timeout_ms,
            min_batch_wait_ms=min_batch_wait_ms
        )

        self.device = device or get_default_device()

        config = ModelConfig(
            hidden_size=2048,
            proj_size=4096,
            tower_depth=12,
            num_heads=8,
            num_features=79,
        )
        self.model = MultiTowerModel(config).to(self.device)

        nparams = sum(p.numel() for p in self.model.parameters())
        print(f"{nparams = }")


        weights_file = hf_hub_download(
            repo_id="jane-street-gpu-mode/hackathon",
            filename="state_dict.pt",
            token=token,
        )
        weights = torch.load(weights_file, weights_only=True)
        self.model.load_state_dict(weights)
        self.model.patch_xlstm()
        self.states = {
            f"SYM_{num:03d}": self.model.init_state(1, self.device)
            for num in range(self.num_symbols)
        }

    def process_batch(
        self, requests_by_symbol: Dict[str, List[PendingRequest]]
    ) -> InferenceResponse:
        with torch.inference_mode():

            unique_ids, preds = [], []

            start = time.time()

            # allowed_syms = [f"SYM_00{i}" for i in range(1, 5)]
            all_states = []
            all_features = []
            all_symbols = []
            all_unique_ids = []

            for symbol, symbol_requests in requests_by_symbol.items():
                # if symbol not in allowed_syms:
                #     continue
                state = self.states[symbol]
                
                for req in symbol_requests:
                    features = torch.tensor([req.features], device=self.device)
                    all_features.append(features)
                    all_states.append(state)
                    all_symbols.append(symbol)
                    all_unique_ids.append(req.unique_id)

            catted_states = batch_concat_states(all_states)

            catted_features = torch.cat(all_features, dim=0)
            pred, state = self.model(catted_features, catted_states)
            
            batch_dim = len(all_symbols)

            # print(pred.shape)
            unbatched = unbatch_states(state, batch_size=batch_dim)
            # print(len(unbatched))
            for i, symbol in enumerate(all_symbols):
                self.states[symbol] = unbatched[i]

            for i in range(batch_dim):
                unique_ids.append(all_unique_ids[i])
                preds.append(pred[i].cpu().squeeze(0).numpy().astype(float).tolist())

            # print(len(preds))
            # print(len(unique_ids))
            # self.states[symbol] = state

            end = time.time()
            elapsed = end - start

            # May not be a bad idea to print less often!
            
            #print(f"{len(preds) = }, {elapsed = }, {elapsed / len(preds) = }")

            return InferenceResponse(
                unique_ids=unique_ids, predictions=preds, client_timestamp=time.time()
            )


def main():
    parser = argparse.ArgumentParser(description="Example inference client")
    parser.add_argument("--host", type=str, default="localhost", help="Server hostname")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument(
        "--num-symbols",
        type=int,
        default=20,
        help="Number of symbols in the tradeable universe",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face token to download the model (for testing before the hackathon)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Target batch size for processing",
    )
    parser.add_argument(
        "--batch-timeout",
        type=float,
        default=10.0,
        help="Maximum wait time in ms before processing batch",
    )
    parser.add_argument(
        "--min-wait",
        type=float,
        default=1.0,
        help="Minimum wait time in ms before processing any batch",
    )

    args = parser.parse_args()
    client = NnInferenceClient(
        num_symbols=args.num_symbols,
        server_host=args.host,
        server_port=args.port,
        token=args.token,
        batch_size_target=args.batch_size,
        batch_timeout_ms=args.batch_timeout,
        min_batch_wait_ms=args.min_wait,
    )

    client.run()


if __name__ == "__main__":
    main()
