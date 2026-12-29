# MIG (Multi-Instance GPU)

`nvidia/a100`, `nvidia/a100-80gb-pcie`, `nvidia/a100-sxm4-40gb` and `nvidia/h100` can be partitioned as NVIDIA's MIG
user guide describes. Everything else answers "Not Supported". MIG is off until a tool enables it, and with it off
CUDA behaves as before. A card that has MIG reads "Disabled" in `nvidia-smi` and NVML, not "N/A".

**Nothing here is measured on a card.** The behaviour follows the public documentation.

```sh
nvidia-smi -i 0 -mig 1
nvidia-smi mig -lgip                      # GPU instance profiles (-lgipp: placements)
nvidia-smi mig -i 0 -cgi 9,3g.40gb -C     # two GPU instances, each with its default compute instance
nvidia-smi -L                             # MIG devices and their UUIDs
CUDA_VISIBLE_DEVICES=MIG-... ./app
nvidia-smi mig -dci && nvidia-smi mig -dgi
nvidia-smi -i 0 -mig 0
```

Also: `-lgi`, `-lcip`, `-cci`, `-lci`, with `-gi` and `-ci` selecting. The NVML calls for the same things (mode, profile
info, placements, capacity, create/destroy, MIG device handles, attributes) are in `libnvidia-ml.so.1`.

## What a CUDA program sees

The MIG device alone: the GPU instance's memory, the compute instance's multiprocessors, its `MIG-...` UUID and
"... MIG 3g.40gb" after the name. A program sees one MIG device at most: the first one `CUDA_VISIBLE_DEVICES` names,
or without it the first on the machine. A GPU with MIG enabled and no compute instance is not shown. Compute
instances of one GPU instance are each given its whole memory size; their sharing of it is not enforced.

## Where the figures come from

| Card | Class | Source |
|---|---|---|
| A100 40GB: IDs, memory, SMs, engines, placements | documented | user guide, "Getting Started with MIG" (`-lgip`, `-lgipp`) |
| A100 80GB: names, fractions, IDs | documented | user guide, "Supported MIG Profiles" |
| A100 80GB: SMs and engines (the 40GB's), memory (twice the 40GB's) | inferred | |
| H100 80GB SXM: names, fractions | documented | user guide, "Supported MIG Profiles" |
| H100: SMs and MiB of 1g.10gb, 2g.20gb, 3g.40gb | documented | GPU Operator guide, MIG node labels |
| H100: SMs and MiB of 1g.10gb+me, 1g.20gb, 4g.40gb, 7g.80gb | inferred | from the rows above and the fractions |
| H100: engine counts | not recorded | listed as 0 |
| GPU instance ID numbering | inferred | from the user guide's examples |

## Not modelled

- The table `nvidia-smi` prints with no arguments has no "MIG devices" section (`-L` and `mig -lgi` list them), and the
  listings' layout is narrower than the real tool's.
- L2, copy engine and bandwidth partitioning; P2P; media-extension and graphics profiles beyond `+me`'s counts.
- H100 PCIe, H100 NVL, H200, GH200, A30 and Blackwell have no profile table here.
- `nvidia-smi` needs no root for the setters, and `-mig` takes effect at once (no pending state or GPU reset).
- Mode and instances last as long as the machine's runtime directory (a new session starts with MIG off).
