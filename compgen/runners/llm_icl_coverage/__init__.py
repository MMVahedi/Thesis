"""LLM in-context compositional generalization (coverage-principle) runner.

Evaluation harness for compositional generalization in in-context learning of
LLMs, anchored on the coverage framework (Chang et al., arXiv:2505.20278):
few-shot prompt construction, an OpenAI-compatible chat-completions client,
and coverage-stratified evaluation.

Run it with::

    python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint

See ``config.py``, ``prompts.py``, ``client.py``, ``run.py``, and the runner
README.
"""

from compgen.runners.llm_icl_coverage.client import (
    BudgetExceededError,
    CompletionResult,
    CredentialError,
    OpenAICompatibleClient,
)
from compgen.runners.llm_icl_coverage.config import (
    ICLAnswerFormat,
    ExperimentConfig,
    ModelClientConfig,
    Variant,
    resolve_config_dict,
    small_config,
    smoke_config,
    task_config_for,
)
from compgen.runners.llm_icl_coverage.prompts import (
    ParsedAnswer,
    format_demonstration,
    format_query,
    parse_answer,
    render_prompt,
)

__all__ = [
    "BudgetExceededError",
    "CompletionResult",
    "CredentialError",
    "ExperimentConfig",
    "ICLAnswerFormat",
    "ModelClientConfig",
    "OpenAICompatibleClient",
    "ParsedAnswer",
    "Variant",
    "format_demonstration",
    "format_query",
    "parse_answer",
    "render_prompt",
    "resolve_config_dict",
    "small_config",
    "smoke_config",
    "task_config_for",
]
