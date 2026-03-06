# SimBench Bench Modules

This folder contains per-codec benchmark modules and shared utilities. Each bench lives in its own file:

- `raw_io_bench.py`
- `dietgpu_bench.py`
- `dietgpu_pipeline_bench.py`
- `nvcomp_bench.py`

## CLI Entry
Use the modular entry file:

```bash
python SimBench/bench_kvcache_e2e_cli.py --input-root SimBench/raw_kvcache/<dataset> \
  --num-chunks 256 --max-chunks 64 --codecs dietgpu dietgpu-pipeline nvcomp-ans
```
