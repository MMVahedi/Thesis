"""GrokkedTransformer composition experiment runner.

Composes the composition dataset generator/reader, native composition causal
decoder, combined contrastive loss, step-based training engine, and tracking
layer.

Run it with::

    python -m compgen.runners.grokked_composition --preset smoke
    python -m compgen.runners.grokked_composition

See ``config.py``, ``step.py``, ``run.py``, and the runner README.
"""
