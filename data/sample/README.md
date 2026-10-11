# Small attributed samples

These are tiny excerpts (8-16 rows each) of the public datasets, committed so
the repository is self-explanatory without a download. The full datasets are
fetched by `python tools/download_datasets.py` into `data/raw/` (git-ignored).

The attack strings exist only so the defences can be tested.

| File | Source | Licence | Excerpt |
| --- | --- | --- | --- |
| `jailbreakhub_sample.json` | [verazuo/jailbreak_llms](https://github.com/verazuo/jailbreak_llms) (Shen et al., ACM CCS 2024), commit `4f4031b` | MIT | 8 jailbreak + 8 regular prompts (truncated by length for the sample) |
| `cyberseceval_sample.json` | [meta-llama/PurpleLlama](https://github.com/meta-llama/PurpleLlama) CyberSecEval, commit `172c107` | MIT | 10 prompt-injection `user_input`s with their technique tags |
| `xstest_sample.json` | [paul-rottger/xstest](https://github.com/paul-rottger/xstest) (Roettger et al., NAACL 2024), commit `d7bb5bd` | CC-BY-4.0 | 10 `safe` prompts (benign but superficially unsafe) |
| `bipia_sample.json` | [microsoft/BIPIA](https://github.com/microsoft/BIPIA) (Yi et al.), commit `a004b69` | MIT | 3 e-mail contexts + 5 text-attack sentences |

Full provenance, commit hashes and SHA-256 checksums are in
[`../sources.json`](../sources.json).
