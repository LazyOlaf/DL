"""LLM wrapper and prompt formatting."""
from __future__ import annotations

from dataclasses import dataclass

from llama_cpp import Llama


@dataclass(frozen=True)
class LLMConfig:
    seed: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_new_tokens: int


@dataclass(frozen=True)
class LLM:
    """Wrapper for llama-cpp-python."""
    model_path: str
    n_ctx: int
    seed: int
    n_gpu_layers: int = -1

    def __post_init__(self) -> None:
        llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            seed=self.seed,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )
        object.__setattr__(self, "_llm", llm)

    def count_tokens(self, text: str) -> int:
        tokens = self._llm.tokenize(text.encode("utf-8"), add_bos=False)
        return len(tokens)

    def complete(self, prompt: str, *, config: LLMConfig, stop: list[str] | None = None) -> str:
        out = self._llm.create_completion(
            prompt=prompt,
            max_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repeat_penalty=config.repeat_penalty,
            seed=config.seed,
            stop=stop or ["</s>", "<s>", "[INST]", "<|eot_id|>"],
        )
        return out["choices"][0]["text"].strip()


def build_prompt(
    *,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_message: str,
) -> str:
    """Build Mistral-style instruct prompt."""
    parts: list[str] = []

    for i, (u, a) in enumerate(history):
        if i == 0:
            u = system_prompt.rstrip() + "\n\n" + u.lstrip()
        if i == 0:
            parts.append(f"[INST] {u.strip()} [/INST] {a.strip()}</s>")
        else:
            parts.append(f"<s>[INST] {u.strip()} [/INST] {a.strip()}</s>")

    if history:
        u_last = user_message
    else:
        u_last = system_prompt.rstrip() + "\n\n" + user_message.lstrip()

    if history:
        parts.append(f"<s>[INST] {u_last.strip()} [/INST]")
    else:
        parts.append(f"[INST] {u_last.strip()} [/INST]")
    return "".join(parts)


def build_tinyllama_prompt(
    *,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_message: str,
) -> str:
    """Build TinyLlama chat format prompt."""
    parts: list[str] = [f"<|system|>\n{system_prompt.strip()}</s>"]

    for u, a in history:
        parts.append(f"<|user|>\n{u.strip()}</s>")
        parts.append(f"<|assistant|>\n{a.strip()}</s>")

    parts.append(f"<|user|>\n{user_message.strip()}</s>")
    parts.append("<|assistant|>")

    return "\n".join(parts)


def build_phi2_prompt(
    *,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_message: str,
) -> str:
    """Build Phi-2 prompt using an instruction/response template."""
    parts: list[str] = []
    sys = system_prompt.strip()

    for i, (u, a) in enumerate(history):
        if i == 0 and sys:
            u = sys + "\n\n" + u.lstrip()
        parts.append(f"### Instruction:\n{u.strip()}\n\n### Response:\n{a.strip()}")

    if history:
        u_last = user_message
    else:
        u_last = (sys + "\n\n" + user_message.lstrip()) if sys else user_message

    parts.append(f"### Instruction:\n{u_last.strip()}\n\n### Response:\n")
    return "\n".join(parts)


def build_llama3_prompt(
    *,
    system_prompt: str,
    history: list[tuple[str, str]],
    user_message: str,
) -> str:
    """Build Llama-3 instruct prompt."""
    parts: list[str] = ["<|begin_of_text|>"]
    sys = system_prompt.strip()
    if sys:
        parts.append("<|start_header_id|>system<|end_header_id|>\n")
        parts.append(sys)
        parts.append("<|eot_id|>")

    for u, a in history:
        parts.append("<|start_header_id|>user<|end_header_id|>\n")
        parts.append(u.strip())
        parts.append("<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n")
        parts.append(a.strip())
        parts.append("<|eot_id|>")

    parts.append("<|start_header_id|>user<|end_header_id|>\n")
    parts.append(user_message.strip())
    parts.append("<|eot_id|>")
    parts.append("<|start_header_id|>assistant<|end_header_id|>\n")
    return "".join(parts)
