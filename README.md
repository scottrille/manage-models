# manage-models

Simple tools for managing a library of large language model (LLM) weights against huggingface.co.

## Background

Model repos on Hugging Face change after you download them. Authors push fixes to tokenizers, chat templates, and sometimes the weights themselves, which means a folder downloaded in October and a folder downloaded in December can share a name and behave differently. When the models are hundreds of gigabytes each and live on a shared drive, it also gets hard to answer basic questions: which version is this, did the download finish, and is every file intact?

These two scripts are how I keep that under control:

- `manage_models.py` – keeps a model library folder in sync with a `models.json` config file. Every model is pinned to a specific commit, downloaded into a folder named for that version, and checked file by file against what Hugging Face says should be there.
- `convert_models.sh` – builds GGUF and MLX quantized copies of the models in that library, for running them locally with llama.cpp or MLX.

The library folder can be anywhere: a local disk, an external drive, or a network share. If it is on a share or an external drive, mount it first.

## Requirements

`manage_models.py` needs Python 3.8 or later and uses only the standard library. Downloads go through the Hugging Face CLI (`hf`), which must be on your `PATH`. For gated models, accept the license on the model page and log in with `hf auth login`.

`convert_models.sh` must be run from a Mac because MLX conversion requires Apple silicon. It needs Homebrew, and then:

```bash
brew install cmake git uv
```

## manage_models.py

Run it with no arguments for the full usage text. The short version:

| Command | What it does |
|---|---|
| `list` | Shows the models in the library: format, quantization, parameter count, context length, estimated KV cache size, size on disk, and whether each download is complete. |
| `sync [NAME ...] [--verify]` | Makes every configured model (or just `NAME`) complete. Downloads what is missing and re-downloads files that are the wrong size. `--verify` also checks every file's SHA-256. |
| `add REPO [--name NAME] [--include PATTERN ...] [--revision REV] [--note TEXT] [--sync]` | Adds a Hugging Face repo to `models.json`, pinned to its latest version (or `REV`). `--include` limits it to matching files. |
| `remove NAME [--delete]` | Removes `NAME` from `models.json`. The files stay unless you add `--delete`, which lists them and asks before deleting. |
| `update [NAME ...] [--check]` | Moves configured models to their newest version. `--check` only reports what is newer. |
| `migrate [--dry-run]` | Renames unversioned model folders to the versioned naming scheme. |
| `path NAME` | Prints the folder of `NAME`'s pinned version. `convert_models.sh` uses this. |

A typical first session looks like this:

```bash
./manage_models.py add Qwen/Qwen3.8-27B
./manage_models.py add unsloth/GLM-5.3-Flash-GGUF --name GLM-5.3-Flash-Q3 \
    --include 'UD-Q3_K_XL/*' --include 'mmproj-F16.gguf'
./manage_models.py sync
./manage_models.py list
```

### The library folder

By default the library is the folder the script itself sits in, which means the simplest setup is to copy both scripts into the library folder and run them from there. To keep the scripts somewhere else, pass `--dest DIR` to any command or set `MODELS_DEST`. The config file is `models.json` in the library folder unless you pass `--config FILE`. It is created the first time you run `add`.

### Versioned folders

Folders are named `NAME@DATE-COMMIT`: the date the version was published on Hugging Face and the first 7 characters of its commit, for example `Qwen3.8-27B@2026-11-07-3756181`. An `update` downloads the new version into its own folder and leaves the old one alone, which means you can keep running the old version until you have tried the new one. The trade-off is disk space: old versions stay until you delete them, and `list` shows them marked as `old version` so they are easy to find.

### The config file

`add`, `remove`, and `update` maintain `models.json` for you, and it is plain enough to edit by hand:

```json
{
  "models": [
    {
      "name": "Qwen3.8-27B",
      "repo": "Qwen/Qwen3.8-27B",
      "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
      "date": "2026-11-07",
      "note": "~56 GB, BF16, Apache 2.0"
    }
  ]
}
```

`name`, `repo`, `revision`, and `date` are required. `include` (a list of file patterns) and `note` are optional.

### Completeness checks

`sync` compares every file's size against the Hugging Face listing for the pinned commit, and re-downloads anything missing or the wrong size. That catches interrupted downloads and is fast, but it will not catch a file that is the right size with the wrong contents. `--verify` closes that gap by hashing every file and comparing it to the published SHA-256. It reads the whole model back from disk, which is slow for a model of several hundred gigabytes, so I run it once after a big download rather than every time.

Each synced folder gets a `SOURCE.json` recording the repo, commit, and file list, which is what `list` uses to report completeness without calling Hugging Face.

## convert_models.sh

Run it with no arguments for the full usage text. One-time setup builds llama.cpp and creates the Python environments under `~/llm-tools` (override with `TOOLS`):

```bash
./convert_models.sh setup
```

Every command that converts a model needs to know where the library is. There is no default: pass `--dest DIR` or set `MODELS_DEST`. `manage_models.py` must sit next to `convert_models.sh`, because the script calls it to look up the folder of each model's pinned version.

The general-purpose command is `mlx`, which builds an MLX copy of any safetensors model in `models.json`:

```bash
./convert_models.sh --dest /path/to/models mlx gemma-4-31B 8 4
```

That writes an 8-bit and a 4-bit build into `<dest>/converted` (override with `OUT`), each named for the source version it was built from, for example `gemma-4-31B-MLX-8bit@2026-07-15-5bbc2fb`. Bit widths are 2, 3, 4, 5, 6, or 8, or `bf16` for an unquantized MLX copy. A conversion builds into a `.partial` folder and renames it when done, which means an interrupted run is redone next time rather than mistaken for a finished one.

The other commands are presets for specific models:

| Command | What it builds |
|---|---|
| `qwen27b` | Qwen3.8-27B – GGUF Q8_0, Q6_K, and Q4_K_M plus the vision projector, and MLX 8-bit and 4-bit |
| `flashnext` | Qwen3.8-Flash-Next – GGUF Q8_0 plus the vision projector, and MLX 6-bit |
| `glmflash` | GLM-5.3-Flash – MLX 4-bit (the GGUF comes prebuilt from Unsloth) |
| `all` | All three of the above |
| `setup-glm` | A second llama.cpp build, from Unsloth's branch, that can run GLM-5.3-Flash GGUFs |
| `wired [GB]` | Raises the macOS GPU memory limit until the next reboot. The default is 90% of installed memory. |

Each preset expects its model to be in `models.json` under the name shown, and downloaded.

## Limitations

- GGUF conversion is only available through the presets. The script has a general `mlx` command but no general `gguf` command, which means building GGUF quants of another model takes a small edit to add a preset.
- The presets carry settings that were worked out for those specific models (the group size Flash-Next needs, for example). They are a starting point for your own, not a general recipe.
- The KV cache sizes in `list` are estimates computed from each model's config, for one sequence at 16-bit precision. Use them to compare models, not to budget memory to the gigabyte.
- `wired` changes a system setting with `sudo`. It resets at reboot, but leave the system enough memory to run.

## License

MIT. See [LICENSE](LICENSE).
