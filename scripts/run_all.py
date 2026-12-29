"""Reproduce every table and figure of the paper.

Usage::

    python scripts/run_all.py --data-dir data --out results            # everything (about 1.5 h)
    python scripts/run_all.py --data-dir data --out results --quick    # smoke test (about 20 min)
    python scripts/run_all.py --data-dir data --out results --rebuild-pairs --raw-dir RAW

``RAW`` holds the downloaded public files listed in README.md
(ShareGPT_V3_unfiltered_cleaned_split.json, alpaca_data.json and the GPT-2
tokenizer.json); it is needed only to rebuild the (size, prediction) pairs.
Place ``AzureLLMInferenceTrace_conv.csv`` in ``data/`` as documented in README.md.
"""
import argparse
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import experiments as ex          # noqa: E402
import make_figures as mf         # noqa: E402
import make_tables as mt          # noqa: E402

RAW_FILES = {"sharegpt": "ShareGPT_V3_unfiltered_cleaned_split.json",
             "alpaca": "alpaca_data.json", "tokenizer": "tokenizer.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--rebuild-pairs", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="small sample sizes for a smoke test; numbers differ from the paper")
    ap.add_argument("--only", nargs="*", default=None, help="run only these steps")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    data = pathlib.Path(a.data_dir)
    if a.rebuild_pairs:
        if a.raw_dir is None:
            ap.error("--rebuild-pairs requires --raw-dir")
        raw = pathlib.Path(a.raw_dir)
        missing = [f for f in RAW_FILES.values() if not (raw / f).exists()]
        if missing:
            ap.error(f"missing in {raw}: {', '.join(missing)} (see README.md)")
        import prepare_llm_pairs as plp   # needs tokenizers and scikit-learn
        plp.main(["--sharegpt", str(raw / RAW_FILES["sharegpt"]), "--alpaca", str(raw / RAW_FILES["alpaca"]),
                  "--tokenizer", str(raw / RAW_FILES["tokenizer"]), "--out", str(data)])
    q = a.quick
    azure = data / "AzureLLMInferenceTrace_conv.csv"
    steps = [
        ("E1", lambda: ex.e1_table1(tab, with_reference=not q)),
        ("E1-trunc", lambda: ex.pspjf_truncation(tab)),
        ("E1-sim", lambda: ex.e1_long_simulation(tab, n_jobs=200_000 if q else 20_000_000,
                                                 reps=3 if q else 20, seed=77, tag="_20reps")),
        ("E2", lambda: ex.e2_onebit(tab)),
        ("E2-sim", lambda: ex.e2_onebit_sim(tab, reps=3 if q else 20,
                                            n_jobs=200_000 if q else 10_000_000)),
        ("E3", lambda: ex.e3_simulation(tab, n_atoms=5_000 if q else 50_000,
                                        n_jobs=50_000 if q else 3_000_000)),
        ("E3-gittins", lambda: ex.e3_gittins_sensitivity(tab, n_atoms=5_000 if q else 50_000)),
        ("E4", lambda: ex.e4_scaling(tab)),
        ("E4-extras", lambda: ex.e4_extras(tab)),
        ("E5", lambda: ex.e5_atlas(tab, data, loads=(0.9,) if q else (0.5, 0.7, 0.9))),
        ("E5-quadrature", lambda: ex.e5_quadrature_sensitivity(tab, data)),
        ("E6", lambda: ex.e6_case_study(tab, data, azure, reps=4 if q else 40,
                                        steady_jobs=100_000 if q else 4_000_000)),
        ("E6-native", lambda: ex.e6_native_marks(tab, data, azure, reps=4 if q else 40)),
        ("figures", lambda: mf.main(tab, data, out / "figures")),
        ("tables", lambda: mt.main(tab, out / "latex", data)),
    ]
    for name, f in steps:
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        f()
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
