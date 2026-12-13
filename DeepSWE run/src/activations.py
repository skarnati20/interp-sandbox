from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .generation import validate_generation_budget, validate_sequence_limit


@dataclass
class ExtractionResult:
    """
    Holds residual-stream hidden states and sequence metadata for a forward generation step.
    Provides extensible anchor resolution across pre-generation, post-generation,
    first-token, mean-pooled, and thought-boundary representations.
    """
    completion_text: str
    hidden_states: torch.Tensor  # Shape: [num_layers, total_seq_len, hidden_dim] (float16)
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def supported_anchors(cls) -> list[str]:
        """List of standard named anchor strategies."""
        return [
            "pre_gen",       # Last token of prompt before generation begins
            "post_gen",      # Last token of generated completion
            "first_gen",     # First token of generated completion
            "mean_gen",      # Mean-pooled state across all generated tokens
            "mean_prompt",   # Mean-pooled state across all prompt tokens
            "mean_all",      # Mean-pooled state across prompt + completion
            "thought_end",   # Boundary token where thinking ends and action begins
        ]

    def resolve_anchor(self, anchor: str) -> torch.Tensor:
        """
        Resolves a named anchor or integer offset to a [num_layers, hidden_dim] state tensor.
        """
        norm_anchor = anchor.strip().lower()

        match norm_anchor:
            case "pre_gen":
                return self.hidden_states[:, max(0, self.prompt_tokens - 1), :]

            case "post_gen":
                return self.hidden_states[:, -1, :]

            case "first_gen":
                idx = self.prompt_tokens if self.completion_tokens > 0 else max(0, self.prompt_tokens - 1)
                return self.hidden_states[:, min(idx, self.hidden_states.shape[1] - 1), :]

            case "mean_gen":
                if self.completion_tokens > 0:
                    return self.hidden_states[:, self.prompt_tokens :, :].mean(dim=1)
                return self.hidden_states[:, max(0, self.prompt_tokens - 1), :]

            case "mean_prompt":
                return self.hidden_states[:, : self.prompt_tokens, :].mean(dim=1)

            case "mean_all":
                return self.hidden_states.mean(dim=1)

            case "thought_end":
                return self.resolve_thought_boundary(norm_anchor)

            case _:
                try:
                    return self.hidden_states[:, int(norm_anchor), :]
                except ValueError:
                    raise ValueError(
                        f"Unsupported anchor '{anchor}'. Supported named anchors: {self.supported_anchors()} "
                        f"or relative integer index strings (e.g. '-1', '0')."
                    )

    def resolve_thought_boundary(self, anchor_type: str) -> torch.Tensor:
        """
        Locates the transition token between reasoning/thoughts and the executable command.
        """
        text = self.completion_text
        match = re.search(r"(?:think:?.*?\n|thought:?.*?\n|Action:\s*)", text, re.DOTALL | re.IGNORECASE)

        if match and self.completion_tokens > 1:
            # Estimate token boundary from character offset proportion
            char_boundary = match.end()
            ratio = min(1.0, max(0.0, char_boundary / max(1, len(text))))
            gen_idx = int(round(ratio * (self.completion_tokens - 1)))
            token_idx = min(self.prompt_tokens + gen_idx, self.hidden_states.shape[1] - 1)
            return self.hidden_states[:, token_idx, :]

        return self.resolve_anchor("post_gen")

    @property
    def pre_gen_state(self) -> torch.Tensor:
        """Hidden state at the pre-generation decision token."""
        return self.resolve_anchor("pre_gen")

    @property
    def post_gen_state(self) -> torch.Tensor:
        """Hidden state at the post-generation commitment token."""
        return self.resolve_anchor("post_gen")

    def get_anchor_state(
        self,
        anchor: str = "post_gen",
        layer_ids: Optional[list[int]] = None,
    ) -> torch.Tensor:
        """
        Extracts residual-stream activations at a specific anchor position and layer slice.
        Args:
            anchor: Any supported anchor name ('pre_gen', 'post_gen', 'first_gen',
                    'mean_gen', 'mean_prompt', 'mean_all', 'thought_end')
                    or relative integer offset.
            layer_ids: List of layer indices to select (None for all layers).
        Returns:
            Tensor of shape [len(layer_ids), hidden_dim]
        """
        state = self.resolve_anchor(anchor)
        if layer_ids is not None:
            indices = [min(max(0, l), state.shape[0] - 1) for l in layer_ids]
            return state[indices, :]
        return state


class ActivationExtractor:
    def __init__(
        self,
        model: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: Optional[int] = 16384,
    ):
        validate_sequence_limit(max_seq_len)
        self.device = device
        self.max_seq_len = max_seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(model)

        model_kwargs = {
            "device_map": "auto" if device == "cuda" else None,
            "torch_dtype": torch_dtype,
        }
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                attn_implementation="sdpa",
                **model_kwargs,
            )
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                **model_kwargs,
            )

        if device != "cuda":
            self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def step_forward(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> ExtractionResult:
        validate_generation_budget(self.max_seq_len, max_new_tokens)
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        input_ids = inputs.input_ids

        # Truncate prompt from left if it exceeds max sequence length budget
        if self.max_seq_len is not None and input_ids.shape[1] > (self.max_seq_len - max_new_tokens):
            input_ids = input_ids[:, -(self.max_seq_len - max_new_tokens):]

        prompt_len = input_ids.shape[1]
        input_ids = input_ids.to(self.device)
        attention_mask = torch.ones_like(input_ids).to(self.device)

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "return_dict_in_generate": True,
            "output_hidden_states": False,
        }
        if temperature > 0.0:
            generate_kwargs["temperature"] = temperature

        gen_out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generate_kwargs,
        )

        full_input_ids = gen_out.sequences
        completion_ids = full_input_ids[0, prompt_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        completion_len = completion_ids.shape[0]
        # Generation returns states for tokens used to predict the next token,
        # so its final emitted token (including EOS) has not been forwarded yet.
        # Release generation caches, then forward the exact returned IDs once.
        # This also avoids cache-layout differences across model families.
        del gen_out
        out = self.model(
            input_ids=full_input_ids,
            attention_mask=torch.ones_like(full_input_ids),
            output_hidden_states=True,
            use_cache=False,
        )
        full_hidden_states = torch.stack([
            layer[0].to(torch.float16).cpu() for layer in out.hidden_states[1:]
        ])
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return ExtractionResult(
            completion_text=completion_text,
            hidden_states=full_hidden_states,
            prompt_tokens=prompt_len,
            completion_tokens=completion_len,
        )

    @torch.inference_mode()
    def step_forward_completion(
        self,
        messages: list[dict],
        completion_text: str,
        layer_ids: Optional[list[int]] = None,
        max_seq_len: Optional[int] = None,
    ) -> ExtractionResult:
        """
        Executes a single forward pass over pre-existing messages and completion (teacher-forcing),
        extracting residual stream activations without autoregressive generation.
        """
        validate_sequence_limit(self.max_seq_len)
        validate_sequence_limit(max_seq_len)
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_inputs = self.tokenizer(prompt_text, return_tensors="pt")
        prompt_len = prompt_inputs.input_ids.shape[1]

        completion_inputs = self.tokenizer(
            completion_text, return_tensors="pt", add_special_tokens=False
        )
        completion_len = completion_inputs.input_ids.shape[1]

        full_input_ids = torch.cat(
            [prompt_inputs.input_ids, completion_inputs.input_ids], dim=1
        )

        limit_len = self.max_seq_len if max_seq_len is None else max_seq_len
        if limit_len is not None and full_input_ids.shape[1] > limit_len:
            excess = full_input_ids.shape[1] - limit_len
            full_input_ids = full_input_ids[:, -limit_len:]
            prompt_len = max(0, prompt_len - excess)
            completion_len = min(completion_len, limit_len)

        full_input_ids = full_input_ids.to(self.device)
        attention_mask = torch.ones_like(full_input_ids).to(self.device)

        out = self.model(
            input_ids=full_input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        num_layers = len(out.hidden_states) - 1
        if layer_ids is not None:
            target_indices = [min(max(0, l + 1), num_layers) for l in layer_ids]
        else:
            target_indices = list(range(1, num_layers + 1))

        layer_tensors = [
            out.hidden_states[idx][0].to(torch.float16).cpu()
            for idx in target_indices
        ]
        full_hidden_states = torch.stack(layer_tensors)

        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return ExtractionResult(
            completion_text=completion_text,
            hidden_states=full_hidden_states,
            prompt_tokens=prompt_len,
            completion_tokens=completion_len,
        )
