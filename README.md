# Weave

Weave is a small scripting language, built into a native model viewer, for editing the weights of a trained neural network by intent instead of by offsets.

How it works. You pick weights by address, either /layer/out/in/tap or tensor "*.mlp.down_proj.weight" by name. You pipe them through filters, actions and reads, for example /2..4/*/* -> small 0.02 -> zero. The selection is fixed when the pipe starts, and a script is all-or-nothing: if any statement fails, nothing changes. It has snapshots, undo, loops, functions and a since read that measures how far an edit moved the model.

Formats. It edits .bin, .safetensors and PyTorch .pt/.pth/.ckpt files with the same scripts. Saving patches only the bytes you changed, and loading never executes code from the file.

Receipts. An edit can be saved with a record of the script and the SHA-256 of the input and output. --verify replays it and checks the result byte for byte, and --diff shows what changed per tensor.

Measured on your machine (on synthetic models up to 4.13M parameters):

Locality: at most 4 bytes of file change per edited value.
Atomicity and determinism: failing scripts left the input untouched, and seeded runs were byte-identical.
Accuracy: script statistics matched closed-form expectations to within 0.06%.
Speed: about 69 ms start-up, and about 10 to 13 ns per weight for built-in bulk edits.

Limits. It edits values in existing models and doesn't create or restructure architectures. The new features (tensor addressing, receipts, --verify) are implemented but not benchmarked, and the module split is uncompiled. PyTorch zip files, real transformer checkpoints and trained networks haven't been run through the compiled tool.
