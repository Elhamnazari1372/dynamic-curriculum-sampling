# Data setup

The example uses [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), partitioned by Flesch-Kincaid grade. Obtain the dataset using its published source and comply with the dataset card's terms.

The config downloads this file automatically if it is absent:

[SimpleStories test split Parquet](https://huggingface.co/datasets/SimpleStories/SimpleStories/resolve/main/data/test-00000-of-00001.parquet)

Alternatively, from the repository root:

```bash
curl -L -o data/simplestories-test.parquet https://huggingface.co/datasets/SimpleStories/SimpleStories/resolve/main/data/test-00000-of-00001.parquet
```

On PowerShell use `curl.exe`. The example uses the columns `story` and `flesch_kincaid_grade`. The configured partitions are easy (<2.4), medium (2.4 to <3.6), and hard (>=3.6).

The downloaded file and generated model checkpoints are intentionally excluded from version control. The selected split is used only as a compact training demonstration; it is not a held-out evaluation split in these runs. To conduct a benchmark, use a designated training split and separate validation/test data.

The original example used a Parquet file with SHA-256 `24a513732fd6c1158e33a6130e3977749ae13d583948e5a2198ed53235e29bec`.
