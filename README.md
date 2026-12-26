# Tiny Transformer

Train a causal attention block to recover the first symbol of a four-token sequence.

## Quick start

Use Python 3.12 from the repository root. A virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python app.py
python -m unittest -v
```


## How it works

Integer tokens 0–3 encode a–d and 4 is the query token. Train on 48 sequences with distinct middle symbols. Test on 16 sequences with equal middle symbols. Check a gradient coordinate per parameter tensor numerically.

See [app.py](app.py) for `model` and [test_app.py](test_app.py) for the 3 tests.

## Reference run

Held-out copy accuracy 1.0. The printed matrix shows attention by position.

## Scope

One head, residual MLP, no normalization. This toy copy task does not measure general language understanding.
