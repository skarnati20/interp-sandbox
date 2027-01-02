from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


@dataclass
class ExtractionResult:
    """
    Holds residual-stream hidden states and sequence metadata for a forward generation step.
    Provides extensible anchor resolution across pre-generation, post-generation,
    first-token, mean-pooled, and thought-boundary representations.
    """
    completion_text: str
    hidden_states: Optional[torch.Tensor]  # Shape: [num_layers, total_seq_len, hidden_dim] (float16)
    prompt_tokens: int
    completion_tokens: int
    anchor_states: Optional[dict[str, torch.Tensor]] = None  # anchor -> [num_layers, hidden_dim]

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

        if self.anchor_states is not None and norm_anchor in self.anchor_states:
            return self.anchor_states[norm_anchor]

        if self.hidden_states is None:
            raise ValueError(
                f"Anchor '{anchor}' was not captured during hook extraction "
                f"(available: {list(self.anchor_states) if self.anchor_states else []})."
            )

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


def slice_anchor_1d(
    seq_state: torch.Tensor,  # [seq_len, hidden_dim]
    anchor: str,
    prompt_len: int,
    completion_len: int,
    completion_text: str,
) -> torch.Tensor:
    """Extract a single [hidden_dim] float16 CPU vector for `anchor` from one layer's sequence."""
    norm = anchor.strip().lower()
    seq_len = seq_state.shape[0]

    if norm == "pre_gen":
        vec = seq_state[min(max(0, prompt_len - 1), seq_len - 1)]
    elif norm == "post_gen":
        vec = seq_state[-1]
    elif norm == "first_gen":
        idx = prompt_len if completion_len > 0 else max(0, prompt_len - 1)
        vec = seq_state[min(idx, seq_len - 1)]
    elif norm == "mean_gen":
        if completion_len > 0 and prompt_len < seq_len:
            vec = seq_state[prompt_len:].float().mean(dim=0)
        else:
            vec = seq_state[min(max(0, prompt_len - 1), seq_len - 1)]
    elif norm == "mean_prompt":
        vec = seq_state[: max(1, min(prompt_len, seq_len))].float().mean(dim=0)
    elif norm == "mean_all":
        vec = seq_state.float().mean(dim=0)
    elif norm == "thought_end":
        match = re.search(
            r"(?:think:?.*?\n|thought:?.*?\n|Action:\s*)",
            completion_text,
            re.DOTALL | re.IGNORECASE,
        )
        if match and completion_len > 1:
            ratio = min(1.0, max(0.0, match.end() / max(1, len(completion_text))))
            gen_idx = int(round(ratio * (completion_len - 1)))
            token_idx = min(prompt_len + gen_idx, seq_len - 1)
            vec = seq_state[token_idx]
        else:
            vec = seq_state[-1]
    else:
        try:
            vec = seq_state[int(norm)]
        except ValueError:
            raise ValueError(
                f"Unsupported anchor '{anchor}'. Supported named anchors: {ExtractionResult.supported_anchors()} "
                f"or relative integer index strings (e.g. '-1', '0')."
            )

    return vec.detach().to(device="cpu", dtype=torch.float16).clone()


class ActivationExtractor:
    def __init__(
        self,
        model: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: Optional[int] = 16384,
        max_new_tokens: int = 512,
        enable_thinking: Optional[bool] = None,
    ):
        self.device = device
        self.max_seq_len = max_seq_len
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs = {
            "device_map": "auto" if device == "cuda" else None,
            "torch_dtype": torch_dtype,
        }
        self.model = self.load_model(model, model_kwargs)

        if device != "cuda":
            self.model.to(self.device)
        else:
            # With device_map="auto", place inputs on the embedding layer's device
            self.device = self.model.get_input_embeddings().weight.device
        self.model.eval()

    @staticmethod
    def load_model(model: str, model_kwargs: dict):
        loaders = [cls for cls in (AutoModelForCausalLM, AutoModelForImageTextToText) if cls is not None]
        last_err: Optional[Exception] = None
        for loader in loaders:
            for extra in (
                {"attn_implementation": "sdpa", "use_kernels": False},
                {"use_kernels": False},
                {"attn_implementation": "sdpa"},
                {},
            ):
                try:
                    return loader.from_pretrained(model, **extra, **model_kwargs)
                except (ValueError, KeyError) as e:
                    # Unrecognized model_type for this Auto class -> try next loader
                    last_err = e
                    break
                except Exception as e:
                    last_err = e
        assert last_err is not None
        raise last_err

    def get_backbone_and_layers(self):
        """Locate the text backbone and its decoder block list for hook-based extraction."""
        backbone = getattr(getattr(self.model, "model", None), "language_model", None)
        if backbone is None:
            backbone = getattr(self.model, "model", None) or getattr(self.model, "transformer", None)
        if backbone is None:
            return None, None
        layers = getattr(backbone, "layers", None) or getattr(backbone, "h", None)
        if layers is None:
            return None, None
        return backbone, layers

    def _format_prompt(self, messages: list[dict]) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = self.enable_thinking
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    @torch.inference_mode()
    def step_forward(
        self,
        messages: list[dict],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> ExtractionResult:
        max_new_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        prompt_text = self._format_prompt(messages)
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
            "output_hidden_states": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            generate_kwargs["temperature"] = temperature

        gen_out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generate_kwargs,
        )

        completion_ids = gen_out.sequences[0, prompt_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)

        num_layers = len(gen_out.hidden_states[0]) - 1

        layer_tensors = []
        for l in range(1, num_layers + 1):
            prompt_layer = gen_out.hidden_states[0][l][0]  # [prompt_len, hidden_dim]
            gen_steps = [step[l][0] for step in gen_out.hidden_states[1:]]  # list of [1, hidden_dim]
            if gen_steps:
                full_seq = torch.cat([prompt_layer] + gen_steps, dim=0)
            else:
                full_seq = prompt_layer
            layer_tensors.append(full_seq.to(torch.float16).cpu())

        # Shape: [num_layers, total_seq_len, hidden_dim]
        full_hidden_states = torch.stack(layer_tensors)
        num_completion_hidden_states = full_hidden_states.shape[1] - prompt_len

        del gen_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return ExtractionResult(
            completion_text=completion_text,
            hidden_states=full_hidden_states,
            prompt_tokens=prompt_len,
            completion_tokens=num_completion_hidden_states,
        )

    @torch.inference_mode()
    def step_forward_completion(
        self,
        messages: list[dict],
        completion_text: str,
        layer_ids: Optional[list[int]] = None,
        max_seq_len: Optional[int] = None,
        anchors: Optional[list[str]] = None,
    ) -> ExtractionResult:
        """
        Executes a single forward pass over pre-existing messages and completion (teacher-forcing),
        extracting residual stream activations without autoregressive generation.
        """
        prompt_text = self._format_prompt(messages)
        prompt_inputs = self.tokenizer(prompt_text, return_tensors="pt")
        prompt_len = prompt_inputs.input_ids.shape[1]

        completion_inputs = self.tokenizer(
            completion_text, return_tensors="pt", add_special_tokens=False
        )
        completion_len = completion_inputs.input_ids.shape[1]

        full_input_ids = torch.cat(
            [prompt_inputs.input_ids, completion_inputs.input_ids], dim=1
        )

        limit_len = max_seq_len or self.max_seq_len
        if limit_len is not None and full_input_ids.shape[1] > limit_len:
            excess = full_input_ids.shape[1] - limit_len
            full_input_ids = full_input_ids[:, -limit_len:]
            prompt_len = max(0, prompt_len - excess)
            completion_len = min(completion_len, limit_len)

        full_input_ids = full_input_ids.to(self.device)
        attention_mask = torch.ones_like(full_input_ids).to(self.device)

        backbone, blocks = self.get_backbone_and_layers()
        if backbone is not None and blocks is not None:
            num_layers = len(blocks)
            if layer_ids:
                target_layers = [min(max(0, l), num_layers - 1) for l in layer_ids]
            else:
                target_layers = list(range(num_layers))

            unique_layers = sorted(set(target_layers))
            norm_anchors = [a.strip().lower() for a in anchors] if anchors else None
            captured: dict[int, dict[str, torch.Tensor] | torch.Tensor] = {}
            hooks = []

            def make_hook(layer_idx: int):
                def hook(module, inputs, output):
                    seq = output[0] if isinstance(output, tuple) else output
                    seq_2d = seq[0]  # [seq_len, hidden_dim]
                    if norm_anchors is not None:
                        captured[layer_idx] = {
                            a: slice_anchor_1d(seq_2d, a, prompt_len, completion_len, completion_text)
                            for a in norm_anchors
                        }
                    else:
                        captured[layer_idx] = seq_2d.detach().to(device="cpu", dtype=torch.float16).clone()
                return hook

            try:
                for l_idx in unique_layers:
                    hooks.append(blocks[l_idx].register_forward_hook(make_hook(l_idx)))
                backbone_out = backbone(
                    input_ids=full_input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=False,
                )
                del backbone_out
            finally:
                for h in hooks:
                    h.remove()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if norm_anchors is not None:
                anchor_states = {
                    a: torch.stack([captured[l][a] for l in target_layers], dim=0)
                    for a in norm_anchors
                }
                return ExtractionResult(
                    completion_text=completion_text,
                    hidden_states=None,
                    prompt_tokens=prompt_len,
                    completion_tokens=completion_len,
                    anchor_states=anchor_states,
                )

            full_hidden_states = torch.stack([captured[l] for l in target_layers], dim=0)
            return ExtractionResult(
                completion_text=completion_text,
                hidden_states=full_hidden_states,
                prompt_tokens=prompt_len,
                completion_tokens=completion_len,
            )

        out = self.model(
            input_ids=full_input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )

        num_layers = len(out.hidden_states) - 1
        if layer_ids:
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
