# PredQ

PredQ is a Python library for evaluating mean response times of single-server (M/G/1) scheduling policies with job-size predictions via piecewise-affine rank programs, together with an independent event-driven simulator.

## Installation

Python 3.9+ with NumPy and SciPy (Numba for the simulator; exact pinned versions in `requirements.txt`):

```bash
pip install -e ".[experiments,test]"
```

## Quick Usage

```python
import predq as pq

pop = pq.Population.from_model(pq.Exponential(1.0), pq.ExponentialError())
res = pq.solve(pq.SPRPT(), pop, load=0.9)
print(res.mean)
```

## Tests and Replication

Run the unit test suite (43 tests):

```bash
pytest -q
```

Reproduce all tables, macros, and figures after placing the required public data files (see below):

```bash
python scripts/run_all.py --data-dir data --out results
```

Use `--quick` for a reduced-scale smoke test or `--only E1 E2 ...` to run selected steps.

## Upstream Data Sources and Licenses

No raw or derived datasets are distributed in this code package. To run the LLM error-atlas and trace-replay experiments (`E5`, `E6`), download the following public files:

1. **ShareGPT:** `ShareGPT_V3_unfiltered_cleaned_split.json` from `https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered` (see Hugging Face dataset card terms).
2. **Stanford Alpaca:** `alpaca_data.json` from `https://github.com/tatsu-lab/stanford_alpaca` (CC BY-NC 4.0, non-commercial use; Taori et al., 2023).
3. **GPT-2 Tokenizer:** `tokenizer.json` from `https://huggingface.co/openai-community/gpt2` (MIT License; Radford et al., 2019).
4. **Azure LLM Inference Trace 2023:** `AzureLLMInferenceTrace_conv.csv` from `https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md` (CC BY 4.0; Patel et al., 2024).

Place files (1)–(3) in a directory `RAW`, place file (4) at `data/AzureLLMInferenceTrace_conv.csv`, and rebuild the derived token-count pair CSVs with:

```bash
python scripts/run_all.py --rebuild-pairs --raw-dir RAW --data-dir data --out results
```

## License

All software and scripts in this repository are released under the [MIT License](LICENSE). Upstream datasets retain their respective source licenses listed above.
