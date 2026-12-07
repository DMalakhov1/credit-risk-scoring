# Colab FAST benchmark (manual, synthetic data first)

This project remains local-first. Colab is an optional free compute environment for the **same** `src/credit_risk/benchmark.py` code and FAST profile. The notebook verifies and extracts a local source ZIP, then calls that module. It does not mount Google Drive, clone a repository, upload credit data, or run STANDARD/FULL. A GitHub push is not required.

## Prepare the source snapshot

1. Use the prepared local `dist/credit-risk-colab-fast.zip` and its `dist/credit-risk-colab-fast.zip.sha256` checksum. Preserve this original ZIP for verification of run `dd3634532f4b0768`; rebuilding it after source edits creates a different snapshot. The ZIP contains only the explicit code/config allowlist and `BUNDLE_MANIFEST.json` with SHA-256 for each included source file. It has no `.git`; the current Git HEAD is **not** an identity for this uncommitted bundle. The Colab run records the ZIP SHA-256, code fingerprint, package versions and synthetic dataset hash.
2. Verify the ZIP SHA-256 locally before upload. Do not include `data/raw/`, `data/processed/`, models, credentials or other local files.
3. Keep the Colab run **synthetic only**. The [Hugging Face dataset card](https://huggingface.co/datasets/deburky/home-credit-credit-risk-model-stability) labels the license `other`, and the [Kaggle rules page](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules) did not expose readable terms. Local analysis does not establish permission for cloud processing of real credit rows. Cloud processing of real credit rows, even in a temporary Colab VM or a manually mounted Drive, requires a separate source-terms review and explicit owner approval. Do not place real or derived credit data in GitHub or Drive.

## VS Code-first Colab CPU run

1. Open `notebooks/colab_runner.ipynb` in VS Code. Use the local `credit-risk` Conda kernel for local notebooks and the official Google Colab extension's remote kernel for this synthetic benchmark. The verified run used Google.colab v0.9.7, server alias `Risk-CPU`. Use **Upload to Colab** to place `dist/credit-risk-colab-fast.zip` at `/content/credit-risk-colab-fast.zip`; keep its local checksum for the return check. A browser session and GitHub push are optional. No token or password belongs in the notebook or ZIP.
2. Select a Colab CPU kernel with Python 3.12, such as runtime **2026.07**. The verified run used Python 3.12.13. This project requires `>=3.12,<3.13`; do not change that requirement silently if a compatible runtime is unavailable.
3. In the archive verification code cell, set `ARCHIVE_PATH` to the uploaded ZIP path and `EXPECTED_ARCHIVE_SHA256` to the supplied 64-character checksum; keep `ENVIRONMENT='COLAB_CPU'`. Run cells in order. Verify the ZIP and every file hash before installing `.[benchmark]` in the disposable runtime using `pyproject.toml`. The macOS `requirements-lock.txt` is not used. The notebook then runs synthetic M00/M01/M05/M07 sequentially. The same command locally is:

   ```bash
   python scripts/run_fast_benchmark.py --config configs/compute/local.yaml --dataset-mode synthetic
   ```

4. Inspect the printed trial statuses. Each completed trial has a JSON result and a `.joblib` model under `data/processed/benchmarks/<run-id>/`, together with `manifest.json`. The manifest records the source ZIP SHA-256 (Git commit is null for this bundle), code fingerprint, dataset hash, seed, package versions, machine characteristics, resource limits and sampled peak RSS. Prediction metrics in FAST outputs are smoke diagnostics, not model selection or final validation.

The [Colab FAQ](https://research.google.com/colaboratory/faq.html) says free GPU availability, runtime lifetime and resource limits vary; no free capacity is guaranteed. Do not buy a paid plan for this task.

## Optional free GPU run

If a free NVIDIA GPU is available, change the runtime type to GPU, rerun setup cells, set `ENVIRONMENT='COLAB_GPU'`, and run the same notebook. The shared runner detects NVIDIA via `nvidia-smi` and runs only CatBoost M05 and XGBoost M07 with GPU settings. If no compatible GPU is visible or a GPU trial fails, retain the failure result and report it; CPU completion does not depend on GPU completion. No GPU run has been executed locally or in Colab as part of this preparation.

## Return and verify results locally

1. Execute the notebook's last cell to create `/content/credit-risk-fast-<run-id>.zip`. Download this synthetic-only ZIP through the extension's **Contents** file interface before the runtime expires. Do not upload it to GitHub or Drive.
2. On the Mac, extract it into an ignored directory whose final name is the `<run-id>` from the ZIP name:

   ```bash
   mkdir -p data/processed/colab_returns/<run-id>
   unzip -n /path/to/credit-risk-fast-<run-id>.zip -d data/processed/colab_returns/<run-id>
   python scripts/verify_colab_results.py data/processed/colab_returns/<run-id> --archive dist/credit-risk-colab-fast.zip
   ```

   Replace the placeholders with the actual run ID and downloaded path. The verifier checks the original ZIP SHA-256, every member against `BUNDLE_MANIFEST.json`, the code fingerprint derived from those archived bytes, approved 23 features, identical synthetic dataset hash, trial hashes and model file checksums. It reads JSON and bytes only; it does **not** unpickle cloud models. A local notebook may gain execution outputs or setup cells after the ZIP was built; the original ZIP is the source snapshot for the returned run.
3. Compare `fit_seconds`, `predict_seconds`, `peak_rss_bytes_sampled` and `model_bytes` from the local and Colab trial JSON files. Compare environment and library versions in both manifests. Peak RSS is sampled every 50 ms; short spikes may be missed, and restricted platforms may prevent measuring child processes. Do not infer STANDARD/FULL limits until these FAST results are reviewed.

To resume after a Colab interruption, manually upload a previously downloaded run ZIP, extract its contents into the same `data/processed/benchmarks/<run-id>/` in the same project checkout, then rerun the notebook with the same source ZIP, package versions, seed and configuration. Completed trials with matching hashes are skipped. A disconnected Colab runtime has ephemeral storage; a run not downloaded cannot be resumed from its lost files.

**Cloud status:** Colab CPU synthetic FAST run `dd3634532f4b0768` completed and strictly verified locally; GPU remains optional and unrun. The run used two CPU threads, 992 sampled Train rows and 1,620 Validation rows. The model fit times were M00 0.358 s, M01 0.064 s, M05 3.131 s and M07 0.504 s. The full benchmark cell took 10.1 s, which includes work beyond fit. The Colab ZIP installation took 64.6 s. These are single-run resource measurements.
