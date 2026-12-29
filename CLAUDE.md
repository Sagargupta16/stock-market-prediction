# CLAUDE.md

> Stacks on the workspace root `CLAUDE.md`, which loads by itself. Only what the code does not show.

LSTM stock-price predictor, an evaluation project and not a trading signal: `SMP.ipynb` is a self-contained Colab demo, and `smp/` is a walk-forward benchmark of a naive baseline, two LSTMs and zero-shot Chronos-2. No deployed service.

## Run and check

```
pip install -r requirements.txt
python -m pytest -q
```

The tests are offline (synthetic data). CI also exports the notebook with `jupyter nbconvert --to python SMP.ipynb` and runs `py_compile` on `SMP.py`; `--to script` writes `SMP.txt`, because the kernelspec has no `language_info`.

The full benchmark (`python -m smp.benchmark`) downloads Chronos-2, takes about 25 minutes on a laptop CPU and overwrites the committed `results/` and `docs/*.png`. For a smoke run:

```
python -m smp.benchmark --no-chronos --epochs 5 --out data/cache/smoke --docs data/cache/smoke
```

## Not visible in the code

- `requirements.txt` is a uv-generated hash lock of `requirements.in`, installed with `--require-hashes`. Bump `requirements.in` and rerun the command in the lock's header; never edit a version in the lock.
- `results/` and `docs/*.png` come from the benchmark (`--from-json results/benchmark.json` redraws them without training). README numbers are copied from `results/benchmark.md`, never typed by hand.
- `SMP.ipynb` does not import `smp/`, so Colab can open it alone. A pipeline change goes in both places.

## Gotchas

- One shared model is trained on all four stocks, but each stock has its own `MinMaxScaler`: inverse-transform with the matching one.
- The last `N = 30` days are held out of both the training windows and the scaler fit. Build training windows per ticker, never on `data_combined`: that leaks the test set and spans tickers.
- `create_inout_sequences` is defined twice in the notebook (training and test cells); keep the two the same.
- AMZN's test closes sit below its training minimum, so slightly negative scaled values are expected.
- Report the naive previous-close baseline next to any model error. It makes no direction call, so "Always up" is the direction baseline.
- Chronos-2 may have seen public prices from the test period in pretraining, so read its row as optimistic.
