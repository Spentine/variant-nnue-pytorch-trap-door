# Training a Trap Door NNUE

This workflow targets the standard Trap Door variant in `variant-nnue-tools-trap-door/src/variants.ini`, configured as `[trapdoor:chess]` with `shrinkPly = 24`. It uses the dedicated `HalfKAv2TrapDoor^` feature set: one of 24 countdown inputs is active on plies 0 through 23, and a separate post-shrink input is active from ply 24 onward. Use this same feature set when training, serializing, and loading the net. Its feature hash and dimensions differ from the older `HalfKAv2^` net.

## 1. Build the matching data generator (MSYS2/Git Bash)

This step uses Unix-style `make`, so run it in an MSYS2 MinGW/UCRT64 or Git Bash terminal, not in PowerShell. In MSYS2 Bash, Windows drive paths use `/c/...` (forward slashes):

```bash
cd /c/GitHub/variant-nnue-tools-trap-door/src
make -j2 ARCH=x86-64 COMP=mingw build
```

`COMP=mingw` keeps the optimized release build while avoiding GCC's link-time optimization path, which can fail to link with some recent MSYS2 GCC versions. Do not use the unmodified upstream data-generator binary: it must implement the same board shrink as the analysis engine.

## 2. Generate separate datasets (PowerShell)

After the engine build finishes, return to PowerShell for the following commands. Use Python 3.9 or newer. The helper loads the variant config into the generator, uses distinct seeds, writes separate `.bin` files, converts each file temporarily to count entries at or beyond ply 24, and stops if either dataset is empty or has no post-shrink samples. It streams progress during generation, reporting total positions, current throughput, elapsed time, and an approximate ETA. ETA is recalculated from recent engine throughput and may vary with system load.

The helper sets only `progress_every`, so each split is written to one `.bin` file by default. The separate generator option `save_every` rotates output into numbered shards; the helper deliberately does not set it.

For a quick pilot, use 100,000 training and 10,000 validation positions with `--depth 5` and verify available disk space and generation speed. For a more useful starting training set, the command below requests one million training and 100,000 validation positions and uses randomized depth 8-10 labels. The generator's live ETA helps estimate the data-generation time on your machine.

```powershell
cd C:\GitHub\variant-nnue-pytorch-trap-door
python .\scripts\generate_trapdoor_data.py `
  --engine C:\GitHub\variant-nnue-tools-trap-door\src\stockfish.exe `
  --engine-runtime-dir C:\msys64\ucrt64\bin `
  --variants-ini C:\GitHub\variant-nnue-tools-trap-door\src\variants.ini `
  --output-dir C:\nnue-data\trapdoor `
  --train-count 1000000 `
  --validation-count 100000 `
  --min-depth 8 `
  --max-depth 10 `
  --progress-every 50000 `
  --threads 2 `
  --seed 42
```

Each progress line includes throughput, elapsed time, and ETA for both datasets combined. `--progress-every` must be a multiple of 5,000. The helper will refuse to overwrite existing `.bin` datasets. Choose a new output directory or move only the specific old output files before a deliberate rerun. Keep training and validation datasets separate.

If training data already exists and only validation data needs generating, rerun the same command with `--validation-only`; it skips the train split and uses `seed + 1` for the validation filename. For example, with training seed 50:

```powershell
python .\scripts\generate_trapdoor_data.py `
  --engine C:\GitHub\variant-nnue-tools-trap-door\src\stockfish.exe `
  --engine-runtime-dir C:\msys64\ucrt64\bin `
  --variants-ini C:\GitHub\variant-nnue-tools-trap-door\src\variants.ini `
  --output-dir C:\nnue-data\trapdoor `
  --train-count 1000000 `
  --validation-count 100000 `
  --min-depth 8 `
  --max-depth 10 `
  --progress-every 50000 `
  --threads 2 `
  --seed 50 `
  --validation-only
```

### Combining older numbered shards

If a previous run produced files such as `trapdoor-train-50.bin`, `trapdoor-train-50_1.bin`, and so on, concatenate them in numeric order into a new file before training. This PowerShell example preserves the original shard files:

```powershell
$base = 'C:\nnue-data\trapdoor\trapdoor-train-50'
$baseFile = "$base.bin"
$directory = Split-Path $baseFile
$stem = [System.IO.Path]::GetFileNameWithoutExtension($baseFile)
$shards = @(
  Get-ChildItem -LiteralPath $directory -Filter "$stem`_*.bin" |
    Where-Object { $_.BaseName -match ('^' + [regex]::Escape($stem) + '_\d+$') } |
    Sort-Object { [int]([regex]::Match($_.BaseName, '_(\d+)$').Groups[1].Value) }
)
$parts = @(Get-Item -LiteralPath $baseFile) + $shards
$merged = "$base-merged.bin"
if (Test-Path -LiteralPath $merged) { throw "Refusing to overwrite $merged" }

$destination = [System.IO.File]::Create($merged)
try {
  foreach ($part in $parts) {
    if (($part.Length % 72) -ne 0) { throw "Incomplete packed record in $($part.FullName)" }
    $source = [System.IO.File]::OpenRead($part.FullName)
    try { $source.CopyTo($destination) } finally { $source.Dispose() }
  }
} finally {
  $destination.Dispose()
}
if ((Get-Item -LiteralPath $merged).Length % 72 -ne 0) { throw 'Merged file has incomplete records.' }
Get-Item -LiteralPath $merged | Select-Object FullName, Length
```

The packed records are 72 bytes each, so a one-million-position merged training file should be 72,000,000 bytes. Use the `-merged.bin` file as the single training-data argument to `train.py`.

## 3. Set up GPU training

The Windows path below uses the CUDA 12.8 requirements. A CUDA-capable NVIDIA GPU is strongly recommended; `--gpus 1` should only be used after confirming `torch.cuda.is_available()` is true.

```powershell
cd C:\GitHub\variant-nnue-pytorch-trap-door
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements-CUDA128.txt
.\compile_data_loader.bat
$env:MSYS2_RUNTIME_DIR = 'C:\msys64\ucrt64\bin'
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`MSYS2_RUNTIME_DIR` lets Python find the compiler runtime DLLs required by `training_data_loader.dll`. Set it to the `bin` directory for the MSYS2 toolchain used to build the loader.

Use a private run directory outside source control for logs and checkpoints. Start conservatively on a 12 GB GPU, then tune batch size and epoch size based on memory and validation metrics:

```powershell
python .\train.py `
  C:\nnue-data\trapdoor\trapdoor-train-42.bin `
  C:\nnue-data\trapdoor\trapdoor-validation-43.bin `
  --gpus 1 `
  --threads 2 `
  --features="HalfKAv2TrapDoor^" `
  --lambda 0.25 `
  --num-workers 1 `
  --batch-size 1024 `
  --epoch-size 1000000 `
  --validation-size 100000 `
  --random-fen-skipping 3 `
  --max_epochs 20 `
  --default_root_dir C:\nnue-runs\trapdoor
```

The Lightning progress bar reports training throughput and an ETA. `--lambda 0.25` blends the engine's search scores (25%) with game results (75%); use more completed, varied games before interpreting the result as playing strength. These are starter values, not a strength guarantee. Choose a checkpoint from the best-performing validation epoch; if CUDA reports out-of-memory, reduce `--batch-size`. Do not reuse the validation dataset for training.

## 4. Serialize and verify the network

Serialize the checkpoint with the same feature set used during training:

```powershell
Get-ChildItem C:\nnue-runs\trapdoor -Filter "*.ckpt" -Recurse |
  Select-Object FullName, LastWriteTime
$checkpoint = Read-Host "Full path of the checkpoint you selected"
python .\serialize.py $checkpoint C:\nnue-runs\trapdoor\trapdoor-HalfKAv2TrapDoor.nnue --features="HalfKAv2TrapDoor^"
```

Load the network with the matching Trap Door Fairy-Stockfish build. Confirm the engine reports that NNUE is enabled and completes a search both before and after the 24-ply shrink:

```text
setoption name EvalFile value C:\nnue-runs\trapdoor\trapdoor-HalfKAv2TrapDoor.nnue
setoption name Use NNUE value true
setoption name UCI_Variant value trapdoor
position startpos
go depth 12
position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 h2h3 c8e6 c1e3 c5e3 f2e3 e6c4 d3c4 d8d7 d1e2 e8e7 b1d2 h7h6 e1f2 b7b6
go depth 12
```

The native engine must first load the same `variants.ini` (for example, start it with `stockfish.exe load variants.ini`). For browser analysis, use the Fairyground Engine settings' **NNUE network file** upload. Name the file with a `trapdoor-` prefix; Fairyground uses that prefix to select the variant. The WASM engine and its NNUE feature implementation must match the trainer.

## 5. Check playing strength

Measure strength separately from training loss. Use a third, unseen set of Trap Door opening positions and a match manager such as cutechess-cli. Play the NNUE-enabled engine against the same build with `Use NNUE=false`, using the same time control, variant configuration, and search settings. Run paired games with colors reversed from each opening, save the PGN, and repeat enough games to report an Elo estimate with its confidence interval. A lower validation loss or one short match is not evidence that the net is stronger; retain the old net unless the match result is convincing.

## Notes

- Store generated `.bin` files, checkpoints, logs, and `.nnue` outputs outside the repositories unless intentionally publishing a network.
- The generated `.nnue` format does not encode the Trap Door rules. The network must be used with an engine that implements those rules and the `HalfKAv2TrapDoor^` feature architecture.
- Training and validation data must come from the same standard Trap Door rules, but must use distinct random seeds and separate files.
- The documented data-generator build uses Fairy-Stockfish's classical evaluator as its teacher. This trains a neural approximation of that evaluator; it is not, by itself, a guarantee of playing strength.
