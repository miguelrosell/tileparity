# First real run on rolandgarros (UZH)

A step-by-step guide for the first run on real data: two samples at one scale (0.5 µm/px, 112 µm tiles), with the mask comparison and the 3-D UMAP QC switched on:

* **ZEN36** — HEST-1k, standard Visium, colorectal cancer (cohort B);
* **A_P1_CRC** — Visium HD, colorectal cancer, patient P1 (cohort A). Up to tileparity 0.5.0 this row downloaded patient P2's section by mistake (section 13).

Everything — software, downloads and runs — happens on the server; nothing is needed on your laptop except a terminal. rolandgarros has 128 CPUs, 512 GB of RAM, 58 TB of disk and an NVIDIA L4 GPU (24 GB); wimbledon is the login node. rolandgarros is shared with the rest of the group, so the jobs below ask for a quarter of it (32 CPUs, 128 GB).

**Two software routes.** The login node has no conda, no module system and no containers, so this guide follows **route A (conda)**, which needs no administrator: conda is installed in your own folder, Nextflow comes from bioconda, and Nextflow creates the pipeline's three software environments from `containers/*/environment.yml`. The whole run is **one SLURM job on rolandgarros**; inside it Nextflow runs every task on that node (its *local* executor), so no partition names or GPU requests per task are needed. Route B (containers) is at the end, for when Apptainer is available.

## 0. One folder for everything

Choose a folder on a large disk and call it `$TP` in what follows. On rolandgarros the home directories are on the server's 58 TB disk, so `$HOME/tileparity` (i.e. `/home/<user>/tileparity`) is the natural choice (`df -h $HOME` shows the free space). Everything goes under it:

```
$TP/
├── miniforge3/      conda itself (~0.5 GB)
├── env.sh           the environment variables, read at the start of every session and job
├── tileparity/      the code (git clone)
├── cache/           Nextflow's files, the pipeline's conda environments (~10 GB), Hugging Face's cache
├── models/uni2h/    the UNI2-h weights (2.7 GB)
├── data/            HEST and Visium HD files (~10 GB for these two samples)
└── runs/<name>/     one folder per run: its job script, job log, Nextflow's log, work/ (tens of GB;
                     keep it while later runs may reuse its tasks, sections 10-11) and results/
```

## 1. Log in and check the machine (5 minutes)

```bash
ssh <user>@wimbledon.mls.uzh.ch         # the login node
srun --pty -c 4 --mem 16G -t 4:00:00 bash               # a shell on rolandgarros, through SLURM
hostname && nproc && free -g && df -h $HOME             # rolandgarros; CPUs, memory, disk
curl -sI https://conda.anaconda.org | head -1           # internet access: "HTTP/2 200" (needed to install and download)
sinfo -o "%P %G %l %c %m"               # SLURM partitions, GPUs (gres), time limits, CPUs and memory per node
srun --gres=gpu:1 -c 1 --mem 1G -t 5 nvidia-smi         # the L4 and its driver (the PyTorch build used needs >= 525)
```

SLURM only shows the GPU to jobs that ask for it: without `--gres=gpu:1`, `nvidia-smi` answers "No devices were found". rolandgarros has a single partition, `main`, which is the default (`main*` in `sinfo`), and its GPU is `gpu:1`, so the job scripts below need no `-p` and ask for the GPU with `--gres=gpu:1`. Type `exit` to leave the `srun` shell when you are done.

## 2. Install conda and Nextflow (once, 10 minutes)

```bash
export TP=$HOME/tileparity               # your folder
mkdir -p $TP && cd $TP
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $TP/miniforge3     # -b: no questions; -p: install here
source $TP/miniforge3/etc/profile.d/conda.sh
conda create -y -n nf -c conda-forge -c bioconda nextflow=26.10.3 openjdk=21 huggingface_hub git
```

`nf` is a small environment with Nextflow, Java 21, git and `huggingface_hub` (for the downloads). Then write `$TP/env.sh`:

```bash
cat > $TP/env.sh <<'END'
export TP=$HOME/tileparity
source $TP/miniforge3/etc/profile.d/conda.sh
conda activate nf
export NXF_HOME=$TP/cache/nextflow              # Nextflow's own files
export NXF_CONDA_CACHEDIR=$TP/cache/conda       # the pipeline's environments: created once, reused by every run
export HF_HOME=$TP/cache/huggingface            # Hugging Face downloads
export PIP_CACHE_DIR=$TP/cache/pip              # pip's downloads while the environments are created
export NXF_OPTS='-Xms1g -Xmx4g'                 # memory of Nextflow itself
mkdir -p $NXF_HOME $NXF_CONDA_CACHEDIR $HF_HOME $PIP_CACHE_DIR   # Nextflow stops if its folder does not exist
END
source $TP/env.sh
nextflow -version && java -version              # 26.10.3 and 21
```

From now on, every session starts with `source $HOME/tileparity/env.sh`.

## 3. Get the code (1 minute)

```bash
cd $TP
git clone https://github.com/miguelrosell/tileparity.git
git -C tileparity log -1 --oneline       # the version you run; later updates: git -C tileparity pull
```

The pipeline is run from this folder (`nextflow run $TP/tileparity`), so the code that runs is exactly the code you see.

## 4. Test the set-up on the synthetic data (20–40 minutes the first time)

The test profile runs the whole pipeline on a tiny synthetic slide (no data and no token needed; UNI2-h runs as a random 1-block network in test mode). Run on the GPU, it is also the first test of the CUDA path. Every run gets its own folder under `$TP/runs/`, with its job script inside; the job starts in the folder it was submitted from (`cd $SLURM_SUBMIT_DIR`), so its log, Nextflow's files, `work/` and `results/` all land in that folder:

```bash
mkdir -p $TP/runs/test && cd $TP/runs/test
cat > test.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_test
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
nvidia-smi
nextflow run $TP/tileparity -profile test,conda,gpu --outdir results -w work
END
sbatch test.sbatch                       # from this folder; prints the job id
squeue -u $USER                          # is it running?
tail -f tp_test_<jobid>.log              # follow it (Ctrl-C stops following, not the job)
```

The first run creates the three environments in `$TP/cache/conda` (Python tools; PyTorch with CUDA, about 3 GB; R with Bioconductor), which takes most of the time; later runs reuse them. It should end with `tileparity finished: results in results`. If it does not, see section 9.

## 5. Download the data (30–60 minutes, mostly waiting)

You need a Hugging Face token (`HF_TOKEN`) with access to `MahmoodLab/hest` and `MahmoodLab/UNI2-h` (request access on both pages first). Downloads can run in `tmux` (so they survive a lost connection) or as a job (`sbatch --wrap "source $HOME/tileparity/env.sh && ..."`).

```bash
source $HOME/tileparity/env.sh
export HF_TOKEN=hf_xxx
```

**HEST-1k, ZEN36** (standard Visium, CRC). The script writes a samplesheet row with HEST's own pixel size:

```bash
python $TP/tileparity/scripts/hest_download.py --ids ZEN36 --outdir $TP/data/hest --samplesheet $TP/data/zen36.csv --cohort B
```

**Visium HD, P1 CRC.** On the 10x Genomics page [Visium HD CytAssist Gene Expression Libraries of Human CRC](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-human-crc), choose the P1 CRC sample and copy the links of two files: the **microscope image** (`.btf`, the H&E image Space Ranger was given, `Visium_HD_Human_Colon_Cancer_tissue_image.btf`; not the CytAssist image) and the **binned outputs** (`.tar.gz`). Put them in a tab-separated table and download:

```bash
printf 'sample\tkind\turl\nA_P1_CRC\timage\t<image link>\nA_P1_CRC\tbinned_outputs\t<binned outputs link>\n' > $TP/data/p1_urls.tsv
bash $TP/tileparity/scripts/download_urls.sh $TP/data/p1_urls.tsv $TP/data/raw
ls $TP/data/raw/A_P1_CRC        # the .btf image and binned_outputs/ (square_002um, square_008um, square_016um)
```

**UNI2-h weights** (2.7 GB, once):

```bash
python $TP/tileparity/bin/tp_download_uni2h.py --outdir $TP/models/uni2h
ls -lh $TP/models/uni2h          # pytorch_model.bin and its checksum
```

## 6. Write the samplesheet

The samplesheet of this run has two rows: the ZEN36 row that `hest_download.py` wrote to `$TP/data/zen36.csv` (with HEST's pixel size and metadata), and a row for the Visium HD sample with the same columns. `tiling` stays empty (grid tiles for both; ZEN36's spots are split between tiles by area), and so does `mpp` for Visium HD (Space Ranger's files give it). This writes it, with the paths in full:

```bash
mkdir -p $TP/runs/two_samples && cd $TP/runs/two_samples
python - <<'END'
import csv, glob, os
tp = os.environ["TP"]
zen = list(csv.DictReader(open(f"{tp}/data/zen36.csv")))
hd = {"sample": "A_P1_CRC", "image": glob.glob(f"{tp}/data/raw/A_P1_CRC/*.btf")[0],
      "spatial": f"{tp}/data/raw/A_P1_CRC/binned_outputs", "spatial_format": "spaceranger_hd",
      "patient": "P1", "condition": "CRC", "cohort": "A"}
columns = list(dict.fromkeys(list(zen[0]) + list(hd)))
with open("samplesheet.csv", "w", newline="") as fh:
    out = csv.DictWriter(fh, fieldnames=columns, restval="")
    out.writeheader()
    out.writerows([hd] + zen)
END
cat samplesheet.csv
```

## 7. Run the two samples

In `$TP/runs/two_samples` (where the samplesheet is), `job.config` tells Nextflow how much of the machine it may use, and `run.sbatch` asks SLURM for a quarter of rolandgarros (32 CPUs, 128 GB) and the GPU; Nextflow then runs all tasks inside that allocation:

```bash
cd $TP/runs/two_samples
cat > job.config <<'END'
// Nextflow runs the tasks inside this SLURM job: never more CPUs and memory at once than the job has
executor {
    name   = 'local'
    cpus   = 32
    memory = '120 GB'
}
END
cat > run.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_two
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.log
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
nvidia-smi
nextflow run $TP/tileparity -profile conda,gpu -c job.config \
    --input samplesheet.csv --outdir results -w work \
    --max_cpus 32 --max_memory '120.GB' --max_time '24.h' \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap \
    -resume
END
sbatch run.sbatch && tail -f tp_two_<jobid>.log
```

* `-profile conda,gpu`: software from the conda environments, UNI2-h on the GPU; no `uzh_rolandgarros` profile here, because that one sends every task to SLURM as a separate job.
* `-c job.config`: inside a job, Nextflow would otherwise count every CPU and all the memory of the machine as its own and could start more tasks at once than the job has room for. 120 of the 128 GB, so that Nextflow itself has room too.
* `--max_cpus 32 --max_memory '120.GB' --max_time '24.h'`: no single task asks for more than the job has (LBP asks for 32 CPUs, so the LBP tasks run one after the other).
* `--uni2h_batch_size 64`: 64 tiles at a time fit the L4's 24 GB.
* `--scales_mpp 0.5`: one scale for this first run. `--mask_compare`: the mask comparison figure. `--min_tissue_extract 0.3`: features from 30 % tissue on, so the 30/50/80 % thresholds can be compared afterwards without rerunning (`keep` still means ≥ 50 %). `--qc_umap`: the 3-D UMAP page.
* By default both extractors read both input sets: the slide (`rgb`) and the slide rebuilt from H and E only (`rgb_he`), with each slide's own H and E colours.
* `-resume`: if the job stops (time limit, error, a fix), submit the same script again: finished tasks are reused.

## 8. What to look at, in this order

Paths are relative to `$TP/runs/two_samples/results/`.

1. `pipeline_info/execution_report_*.html`: did every task finish, how long did each process take and how much memory did it use (this sets the resources of the full cohort).
2. `<sample>/mpp0.5000/prepare/<id>.overlay.png`: the blue units must lie exactly on the tissue (a shift means a wrong image or pixel size).
3. `prepare/<id>.mask_compare.png` and `prepare/<id>.tissue_thresholds.png`: is the saturation mask good enough, and which threshold looks right?
4. `channels/<id>.rgb_he_qc.png`: does the H&E-only version look like the slide, and where did it change? `channels/<id>.channels.json` has the slide's H and E colours (`stain_vectors`; a `note` appears if the standard ones had to be used).
5. `lbp/<id>.lbp_qc.png`: the share of irregular LBP patterns per radius on real tissue (which radii carry information).
6. `qc/mpp0.5000/combined_mpp0.5000.qc_umap.html` (copy it to your laptop, e.g. with `scp`, and open it in a browser): do the two samples separate in every view (batch effect) or only in some, and does `rgb_he` change that?
7. `st/<id>.aggregate.json` and `counts_summary.tsv`: share of molecules in the tiles, counts per tile.
8. `export/mpp0.5000/spe/combined_mpp0.5000.rds` loads in R (`reducedDimNames(spe)` lists `UNI2H_RGB`, `UNI2H_RGB_HE`, `LBP_RGB`, `LBP_RGB_HE`, `INTENSITY_HE`, and after section 11 also `LBP_HE`, `LBP_H`, `LBP_E`), and `metadata(spe)$tileparity$lineage` names the original images.

## 9. If something fails

* The log names the failing process and its work directory; `.command.err` and `.command.log` there hold the error, `.command.sh` the exact command. `.nextflow.log` in the run's folder has Nextflow's side.
* *`nextflow` says it cannot create a path under `cache/`*: the folders of `env.sh` do not exist yet; `source $HOME/tileparity/env.sh` creates them (its last line).
* *`sbatch` cannot find the script, or the results land somewhere else*: submit from the run's folder (`cd $TP/runs/<name>` first); the job works in the folder it was submitted from.
* *Creating a conda environment fails or is slow*: check the internet access (section 1) and the free space in `$TP/cache/conda`.
* *UNI2-h runs on the CPU or fails with CUDA errors*: the job log starts with `nvidia-smi`; if it shows no GPU, the `--gres` line is wrong for this cluster (see `sinfo` in section 1). A driver older than 525 is too old for the PyTorch build of the pipeline.
* *Job pending forever*: `squeue -u $USER` shows the reason, often that other jobs use the CPUs, memory or the GPU (`Resources`); `squeue` shows whose.
* *Out of memory or time*: a task killed for memory or time is retried once with twice the memory and time (up to `--max_memory` and `--max_time`); if it fails again, the error says which process. The whole job has 72 h; resubmitting it continues where it stopped.
* *Pixel-size or alignment errors* from Process 1 are deliberate stops: the message says which sources disagree.

## 10. Clustering the views (`--cluster`, tileparity 0.4.0 or later)

`--cluster` clusters every feature view of every slide on its own and measures how much the views agree ([design.md](design.md#optional-clustering-of-every-view-per-slide---cluster) explains the method). To add it to the run of section 7, update the code and add `--cluster` to the `nextflow run` command of `run.sbatch` (for example after `--qc_umap`), then submit the same script again:

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull               # tileparity 0.4.0 or later
cd $TP/runs/two_samples
nano run.sbatch                          # add --cluster to the nextflow command
sbatch run.sbatch
```

The Python environment gains one package (igraph, for Leiden), so Nextflow creates it again and runs the whole pipeline again once (about as long as the first run, plus a few minutes for the environment); later runs reuse everything. The clustering itself takes about a minute per sample and scale. Then, in `results/<sample>/mpp0.5000/cluster/`:

1. `<id>.cluster_agreement_keep.png`: how much every pair of views agrees at k = 8, and every view with EXPRESSION for k = 2 to 15, against the spatial null (the chance agreement of two patchy maps).
2. `<id>.cluster_maps_keep.png`: the clusters of every view on the slide, coloured after the matching expression clusters.
3. `<id>.cluster_contingency_keep.png`: which clusters of each view correspond to which expression clusters.
4. `<id>.cluster_agreement_extended.png` and `<id>.cluster_maps_extended.png`: the same for the tiles from 30 % tissue on that carry RNA; similar results mean the conclusions do not depend on the 50 % threshold.

For the whole cohort, use a new folder (`$TP/runs/cohort`) with the full samplesheet and the same job script without `--scales_mpp 0.5`, so that the default scales are used (0.2857, 0.5 and 1.0 µm/px; slides scanned more coarsely than 0.2857 µm/px skip that scale with a warning).

## 11. LBP on the stain amounts (`he`, `h`, `e`; tileparity 0.4.1 or later)

UNI2-h needs three channels, so by default fastLBP reads the same three-channel images (`rgb`, `rgb_he`). LBP reads one channel at a time, so it can also read the amounts of haematoxylin and eosin themselves: `he` (H and E side by side, view `LBP_HE`), `h` (H alone, `LBP_H`) and `e` (E alone, `LBP_E`). Comparing them with `LBP_RGB_HE` shows how much fastLBP loses by reading the images made for UNI2-h ([design.md](design.md#the-input-images-of-both-extractors-1b), [faq.md](faq.md#what-each-extractor-receives)). To add them to the run of sections 7 and 10 without starting again:

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull               # update the code; do not clone it again (a new clone runs everything again)
git -C $TP/tileparity log -1 --oneline   # "tileparity 0.4.1: ..." or later
cd $TP/runs/two_samples
ls -d work .nextflow                     # both must still exist: they hold the finished tasks
nano run.sbatch                          # the two changes below; save with Ctrl+O and Enter, leave with Ctrl+X
sbatch run.sbatch                        # prints the job number
```

In the `nextflow run` command of `run.sbatch`, and nothing else:

1. add `--lbp_channels rgb,rgb_he,he,h,e` (for example after `--cluster`, on the same line);
2. replace `--outdir results` with `--outdir results_v0.4.1`: the results of 0.4.0 stay as they are, and the new folder gets a complete set (the reused tasks copy their files there too).

Keep `-resume`: Nextflow reuses every task whose inputs, command and software did not change. The new sets change neither the input images nor UNI2-h, so:

| reused (no time, no GPU) | run again |
|---|---|
| `TILEPARITY_PREPARE`, `TILEPARITY_CHANNELS`, `UNI2H_EMBED`, `TILEPARITY_AGGREGATEST` | `FASTLBP_EXTRACT` (8 channels instead of 6), `TILEPARITY_CLUSTER`, `TILEPARITY_EXPORTSPE`, `TILEPARITY_EXPORTANNDATA`, `TILEPARITY_QCUMAP` |

The software environments do not change. With the two samples at 0.5 µm/px it takes about 20–30 minutes: in the 0.4.0 run fastLBP took 3.5 (ZEN36) and 7.5 minutes (A_P1_CRC), and it now has a third more channels. To follow it:

```bash
squeue -u $USER                          # R = running, PD = waiting
tail -f tp_two_<jobid>.log               # Ctrl+C stops watching, not the job
grep -c "Cached process" .nextflow.log   # the reused tasks: 8 (4 processes x 2 samples)
```

The job log lists only the tasks that run (`[PROCESS ..] ...:FASTLBP_EXTRACT (A_P1_CRC_mpp0.5000)`, …) and ends with `completed=7 failed=0 cached=8`. If `TILEPARITY_PREPARE` or `UNI2H_EMBED` appear among them, the earlier tasks could not be reused (`work/` deleted, a new clone, another option changed); the results are still complete, it only takes as long as the first run.

What is new in `results_v0.4.1/`:

1. `<sample>/mpp0.5000/cluster/<id>.cluster_agreement_keep.png`: the heatmaps have rows and columns for `LBP_HE`, `LBP_H` and `LBP_E`, and the curves a line for each. The question: do they agree more with `EXPRESSION` than `LBP_RGB_HE` does, at k = 8 and over k, above the spatial null and with both methods? The caption ends with the list of views and what each one is.
2. `<id>.cluster_maps_keep.png`: the clusters of the new views on the slide; `<id>.cluster_agreement.tsv` and `clusters.tsv.gz`: the numbers and the labels; `<id>.cluster.json`: `view_descriptions`, what each view is.
3. `qc/mpp0.5000/combined_mpp0.5000.qc_umap.html`: the 3-D UMAP of the new views.
4. `export/mpp0.5000/`: `reducedDims(spe)` and `adata.obsm` add `LBP_HE`, `LBP_H`, `LBP_E` (`X_lbp_he`, `X_lbp_h`, `X_lbp_e`); [output.md](output.md#samplemppscalelbp--output2b) has the table of LBP views.

The `*.lineage.json` of the reused steps (prepare, channels, uni2h, st) keep `"tileparity_version": "0.4.0"`, those of the steps run again say 0.4.1. This is correct: those files were made by 0.4.0, and 0.4.1 computes them in the same way. `pipeline_info/` has the report of this run, with the reused tasks marked as cached.

## 12. Four samples: P2 and P5 added (tileparity 0.5.0 or later)

Two more Visium HD colorectal cancer slides from the same study as P1 (Oliveira et al., *Nature Genetics* 2025; the 10x Genomics page of section 5): patients P2 and P5, same protocol, technology and processing as P1. With ZEN36 they make four samples, three of one technology. The run also switches on what 0.5.0 adds: the redundancy between the image views (`--redundancy`) and the comparison of three preparations of the LBP histograms (`--cluster_lbp_recipes`). It is a new run in a new folder, so nothing of the earlier runs changes.

**1. Update the code and check the links** (each `curl` should print a line with `200`):

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.5.0: ..." or later
{ printf 'sample\tkind\turl\n'; grep -E 'P2_CRC|P5_CRC' $TP/tileparity/assets/cohort_a_10x_urls.tsv; } > $TP/data/p2_p5_urls.tsv
cut -f3 $TP/data/p2_p5_urls.tsv | tail -n +2 | while read u; do curl -sI "$u" | head -1; done
```

If a link does not answer `200`, copy the right one from the 10x Genomics page (sample P2 or P5 CRC: the microscope image `.btf` and the binned outputs `.tar.gz`) into `$TP/data/p2_p5_urls.tsv`.

**2. Download** (about 20 GB; as a job, so that it survives a lost connection):

```bash
sbatch --job-name=dl_p2p5 --time=04:00:00 --output=$TP/data/dl_p2p5_%j.log \
    --wrap "bash $TP/tileparity/scripts/download_urls.sh $TP/data/p2_p5_urls.tsv $TP/data/raw"
squeue -u $USER                                   # wait until it is gone
ls $TP/data/raw/A_P2_CRC $TP/data/raw/A_P5_CRC    # each: the .btf image and binned_outputs/
```

**3. The samplesheet**: the two rows of the first run and two new ones.

```bash
mkdir -p $TP/runs/four_samples && cd $TP/runs/four_samples
python - <<'END'
import csv, glob, os
tp = os.environ["TP"]
rows = list(csv.DictReader(open(f"{tp}/runs/two_samples/samplesheet.csv")))
for p in ("P2", "P5"):
    rows.append({"sample": f"A_{p}_CRC", "image": glob.glob(f"{tp}/data/raw/A_{p}_CRC/*.btf")[0],
                 "spatial": f"{tp}/data/raw/A_{p}_CRC/binned_outputs", "spatial_format": "spaceranger_hd",
                 "patient": p, "condition": "CRC", "cohort": "A"})
columns = list(dict.fromkeys(k for r in rows for k in r))
with open("samplesheet.csv", "w", newline="") as fh:
    out = csv.DictWriter(fh, fieldnames=columns, restval="")
    out.writeheader()
    out.writerows(rows)
END
cat samplesheet.csv                                # four rows: A_P1_CRC, ZEN36, A_P2_CRC, A_P5_CRC
```

**4. The job script and the run**: the options of the earlier runs, plus the clustering, the redundancy and the three LBP preparations.

```bash
cat > run.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_four
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
nextflow run $TP/tileparity -profile conda,gpu -c job.config \
    --input samplesheet.csv --outdir results -w work \
    --max_cpus 32 --max_memory '120.GB' --max_time '24.h' \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap \
    --lbp_channels rgb,rgb_he,he,h,e \
    --cluster --redundancy --cluster_lbp_recipes hellinger,scanpy,zscore \
    -resume
END
sbatch run.sbatch                                  # prints the job number
squeue -u $USER
tail -f tp_four_<job number>.log                   # Ctrl+C stops watching, not the job
```

Every step runs for the four samples (a new folder reuses nothing), so it takes about as long as two first runs: roughly 1.5–2 hours. The software environments are those of 0.4.x, so none is created again. It ends with `[SUCCESS] completed=... failed=0` and `tileparity finished: results in results`.

**5. What to look at**, per sample in `results/<sample>/mpp0.5000/cluster/`:

1. `<id>.cluster_agreement_keep.png`, maps and contingency tables, as before, now for four slides.
2. `<id>.redundancy_keep.png`: how much of each image view the others predict (rows predict columns), and, for UNI2-h and LBP on the same pixels, how much of each principal component. `<id>.redundancy.tsv` has the numbers.
3. `<id>.redundancy_maps_keep.png`: where on the slide each of the two has what the other does not predict.
4. `<id>.cluster_lbp_recipes_keep.png`: the three preparations of every LBP view against expression.

**6. Package and send** (as in section 11):

```bash
cd $TP/runs/four_samples
tar czf tp_v050.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results tp_four_<job number>.log run.sbatch samplesheet.csv
ls -lh tp_v050.tgz
```

From a terminal on the laptop: `scp <user>@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v050.tgz ~/`.

## 13. Colorectal cancer, Visium HD: the real P1, the patch sweep and relevance (tileparity 0.6.0 or later)

Up to 0.5.0 the table of links pointed `A_P1_CRC` to 10x Genomics' unsuffixed dataset, which is patient P2's section processed a second time (`docs/decisions.md`). 0.6.0 points to the real P1. This section downloads it, keeps the old folder under another name, and reruns the four-sample folder of section 12 with the new analyses: P2, P5 and ZEN36 reuse their earlier steps (`-resume`), so only P1 and the analyses run again.

**1. Update the code and check the P1 links** (two lines with `200`):

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.6.0: ..." or later
{ printf 'sample\tkind\turl\n'; grep -E '^A_P1_CRC' $TP/tileparity/assets/cohort_a_10x_urls.tsv; } > $TP/data/p1_real_urls.tsv
cut -f3 $TP/data/p1_real_urls.tsv | tail -n +2 | while read u; do curl -sI "$u" | head -1; done
```

**2. Keep the old folder under its real name and download P1** (about 25 GB):

```bash
mv $TP/data/raw/A_P1_CRC $TP/data/raw/A_P2_CRC_unsuffixed      # P2's section, processed a second time
sbatch --job-name=dl_p1 --time=04:00:00 --output=$TP/data/dl_p1_%j.log \
    --wrap "bash $TP/tileparity/scripts/download_urls.sh $TP/data/p1_real_urls.tsv $TP/data/raw"
squeue -u $USER                                                 # wait until it is gone
ls $TP/data/raw/A_P1_CRC                                        # ..._P1_tissue_image.btf and binned_outputs/
```

**3. The samplesheet**: the row of A_P1_CRC now points to the real P1 (the old samplesheet is kept).

```bash
cd $TP/runs/four_samples
cp samplesheet.csv samplesheet_v050.csv
python - <<'END'
import csv, glob, os
tp = os.environ["TP"]
rows = list(csv.DictReader(open("samplesheet.csv")))
for r in rows:
    if r["sample"] == "A_P1_CRC":
        r["image"] = glob.glob(f"{tp}/data/raw/A_P1_CRC/*_P1_tissue_image.btf")[0]
        r["spatial"] = f"{tp}/data/raw/A_P1_CRC/binned_outputs"
with open("samplesheet.csv", "w", newline="") as fh:
    out = csv.DictWriter(fh, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
END
grep A_P1_CRC samplesheet.csv                                   # the image ends in _P1_tissue_image.btf
```

**4. The job script and the run.** The options of section 12 (without the three LBP preparations, decided in 0.5.0: `docs/decisions.md`), plus `--relevance` and `--patch_sweep`; the clustering now also writes the corrected ARI, F1, stability, galleries and the cohort summary by default. Results go to a new folder, `results_v060`.

```bash
cat > run_v060.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_crc060
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
nextflow run $TP/tileparity -profile conda,gpu -c job.config \
    --input samplesheet.csv --outdir results_v060 -w work \
    --max_cpus 32 --max_memory '120.GB' --max_time '24.h' \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap \
    --lbp_channels rgb,rgb_he,he,h,e \
    --cluster --redundancy --relevance --patch_sweep \
    -resume
END
sbatch run_v060.sbatch
squeue -u $USER
tail -f tp_crc060_<job number>.log                 # Ctrl+C stops watching, not the job
```

The log should list only A_P1_CRC's steps and the analyses as new tasks; P2, P5 and ZEN36's preparation, UNI2-h, fastLBP and expression come from the cache. Roughly 1–2 hours (P1's UNI2-h and fastLBP, the patch sweep of the three Visium HD slides, the clustering of four).

**5. What to look at**: `results_v060/cohort/mpp0.5000/cohort_mpp0.5000.report.html` first (every slide together, every figure explained), then per slide `cluster/` (agreement, F1, stability, redundancy, relevance), `gallery/` and, for the Visium HD slides, `patch_sweep/`.

**6. Package and send**:

```bash
cd $TP/runs/four_samples
tar czf tp_v060_crc.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v060 tp_crc060_*.log run_v060.sbatch samplesheet.csv
ls -lh tp_v060_crc.tgz
```

## 14. Inflammatory skin diseases from HEST-1k (tileparity 0.6.0 or later)

Schäbitz et al., *Nature Communications* 2022: standard Visium sections of psoriasis, atopic dermatitis and lichen planus, of lesional skin and of non-lesional skin of the same patients, two sections per biopsy. HEST-1k holds 59 of them; `assets/cohort_c_skin_hest.tsv` lists them with patient, disease, lesion and replicate (read from HEST's sample descriptions). `hest_download.py` leaves out the 7 sections that carry biopsies of two patients and the 2 coarser than 0.6 µm/px, which leaves 50 sections of 13 patients, 12 of them with both lesional and non-lesional skin (atopic dermatitis 4, lichen planus 5, psoriasis 3).

**1. Download** (access to `MahmoodLab/hest` is the one used for ZEN36):

```bash
source $HOME/tileparity/env.sh
export HF_TOKEN=hf_xxx
git -C $TP/tileparity pull
python $TP/tileparity/scripts/hest_download.py --from-tsv $TP/tileparity/assets/cohort_c_skin_hest.tsv \
    --outdir $TP/data/hest --samplesheet $TP/data/skin.csv --cohort C --dry-run      # lists the 50 sections
sbatch --job-name=dl_skin --time=06:00:00 --output=$TP/data/dl_skin_%j.log --export=ALL \
    --wrap "python $TP/tileparity/scripts/hest_download.py --from-tsv $TP/tileparity/assets/cohort_c_skin_hest.tsv --outdir $TP/data/hest --samplesheet $TP/data/skin.csv --cohort C"
squeue -u $USER                                   # wait until it is gone
wc -l $TP/data/skin.csv                           # 51 lines: the header and 50 sections
```

**2. The run.** Most sections are scanned at 0.53 µm/px, 5 % coarser than the analysis scale: `--upsample_tolerance 0.06` lets the pipeline resample them to 0.5 µm/px, so that the tiles are the same 112 µm as in the colorectal slides. The cohort summary compares lesional with non-lesional skin (`--cohort_group lesion`), patient by patient (`--cohort_pair patient`).

```bash
mkdir -p $TP/runs/skin && cd $TP/runs/skin
cp $TP/data/skin.csv samplesheet.csv
cat > run.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_skin
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
nextflow run $TP/tileparity -profile conda,gpu -c job.config \
    --input samplesheet.csv --outdir results -w work \
    --max_cpus 32 --max_memory '120.GB' --max_time '24.h' \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --upsample_tolerance 0.06 --qc_umap \
    --cluster --redundancy --relevance --cohort_group lesion --cohort_pair patient \
    -resume
END
sbatch run.sbatch
tail -f tp_skin_<job number>.log
```

The biopsies are small (a few hundred tiles each), so the 50 sections take a few hours in all. Look first at `results/cohort/mpp0.5000/cohort_mpp0.5000.report.html`, then at `cohort_mpp0.5000.groups.png` (lesional against non-lesional, one line per patient).

**3. Package and send**:

```bash
cd $TP/runs/skin
tar czf tp_v060_skin.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results tp_skin_*.log run.sbatch samplesheet.csv
ls -lh tp_v060_skin.tgz
```

## 15. Colorectal cancer with tileparity 0.7.0: genes, domains and texture

The four-sample folder of sections 12 and 13 again, with the 0.7.0 analyses: the corrected per-gene null (199 moves), the noise ceiling, the gene partition, the domain markers and the texture features against genes. A second run thins the counts to the depth of the skin slides (about 1,000 molecules per tile against about 48,000), to see which results depend on depth. Both runs reuse the earlier steps (`-resume`): only the clustering step, the galleries, the cohort summary and the exports run again.

**1. Update the code**:

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.7.0: ..." or later
```

**2. Is the cache of the 0.6.0 run still there?**

```bash
cd $TP/runs/four_samples
ls -d work .nextflow results_v060               # three names: the cache is there
du -sh work                                     # its size (tens to hundreds of GB)
nextflow log | tail -3                          # the last runs of this folder; the newest is the 0.6.0 run
```

If `work` is gone, the same job still works: every step is computed again (UNI2-h on the GPU, fastLBP, the patch sweep), a few hours instead of about one. The data in `$TP/data/raw` must still be there (`ls $TP/data/raw`).

**3. The job script**: two runs one after the other in the same folder, so that the second reuses the first's cache. The first writes `results_v070` (the options of section 13 plus `--markers --texture_genes`); the second writes `results_v070_thin1000` (counts thinned to a median of 1,000 molecules per tile; no galleries, no exports, no patch sweep: they would not change or do not use the thinned counts).

```bash
cat > run_v070.sbatch <<'END'
#!/bin/bash
#SBATCH --job-name=tp_crc070
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
set -e
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
COMMON="-profile conda,gpu -c job.config --input samplesheet.csv -w work \
    --max_cpus 32 --max_memory 120.GB --max_time 24.h \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap \
    --lbp_channels rgb,rgb_he,he,h,e \
    --cluster --redundancy --relevance --markers --texture_genes"
nextflow run $TP/tileparity $COMMON --outdir results_v070 --patch_sweep -resume
nextflow run $TP/tileparity $COMMON --outdir results_v070_thin1000 --expression_thin_to 1000 \
    --cluster_gallery false --skip_anndata --skip_spe -resume
END
sbatch run_v070.sbatch
squeue -u $USER
tail -f tp_crc070_<job number>.log                 # Ctrl+C stops watching, not the job
```

In the log of the first run, `TILEPARITY_PREPARE`, `UNI2H_EMBED`, `FASTLBP_EXTRACT`, `TILEPARITY_AGGREGATEST` and `TILEPARITY_PATCH_SWEEP` should say `cached`; `TILEPARITY_CLUSTER` runs once per slide (about 10–20 minutes each: the per-gene null fits 3 views × 199 moved maps), then the galleries, the cohort summary and the exports. The second run repeats only the clustering step and the cohort summary. When the job has ended: `sacct -j <job number> --format=JobID,State,Elapsed,MaxRSS`.

**4. What to look at**, in `results_v070/cohort/mpp0.5000/`:

1. `report.html`: every figure and, at the end, the expression domains of every slide with the F1 of every view and their markers.
2. `ari_by_k_corrected.png` and `ari_by_k.tsv`: agreement by k corrected for the spatial null, the best k of every view.
3. `relevance.png`: R² and the share of the reachable; `gene_partition.png`: how much of what the image predicts of the genes is shared by UNI2-h and LBP.
4. `texture_genes.png` and `texture_genes.tsv.gz`: texture–gene associations replicated across slides.
5. Per slide (`<slide>/mpp0.5000/cluster/`): `cluster_markers_keep.png` (the domains LBP misses, with their markers), `relevance_genes_keep.png`, `relevance_gene_partition_keep.png`, `texture_genes_keep.png`.

Then the same files in `results_v070_thin1000/`: what stays the same at the depth of the skin slides holds for skin as well; what drops is a matter of depth.

**5. Package and send**:

```bash
cd $TP/runs/four_samples
tar czf tp_v070_crc.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v070 results_v070_thin1000 tp_crc070_*.log run_v070.sbatch samplesheet.csv
ls -lh tp_v070_crc.tgz
```

From a terminal on the laptop: `scp <user>@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v070_crc.tgz ~/`.

## 16. Colorectal cancer with tileparity 0.7.1: the fixes and the patch sweep gene by gene

The same folder and the same two runs as section 15, with 0.7.1: the noise ceiling and the spatial null of R² corrected, the partition figures redrawn, and the patch sweep followed gene by gene. Since 0.7.1 the clustering step, the patch sweep and the cohort summary carry the pipeline version on their command line, so `-resume` runs them again (and the steps that use their outputs: galleries, exports) while everything before them stays cached.

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.7.1: ..." or later
cd $TP/runs/four_samples
sed -e 's/tp_crc070/tp_crc071/' -e 's/results_v070/results_v071/g' run_v070.sbatch > run_v071.sbatch
grep -n "results_v071\|tp_crc071" run_v071.sbatch  # three lines: the job name and the two outdirs
sbatch run_v071.sbatch
squeue -u $USER                                  # ONE job; submit only once (Ctrl+C on tail does not stop it)
tail -n 15 tp_crc071_<job number>.log            # look now and then; the job ends when squeue shows nothing
sacct -j <job number> --format=JobID,State,Elapsed,MaxRSS
```

In the log, `TILEPARITY_PREPARE`, `UNI2H_EMBED`, `FASTLBP_EXTRACT` and `TILEPARITY_AGGREGATEST` say `cached`; `TILEPARITY_CLUSTER` (4 slides), `TILEPARITY_PATCH_SWEEP` (3 Visium HD slides; the slowest step) and the cohort run again. Probably one to three hours in all.

**What to look at** (`results_v071/cohort/mpp0.5000/` and the slides' `cluster/` and `patch_sweep/` folders):

1. `relevance.png`: the share of the reachable with the corrected ceiling. Check: the same view should have about the same share in `results_v071` and in `results_v071_thin1000` (the share no longer depends on the depth; in 0.7.0 it rose above 1 when thinned).
2. `partition.png` (new) and `gene_partition.png`: bars from 0 to 1 with only UNI2-h, shared, only LBP and what neither predicts.
3. `patch_sweep.png`: a, the expression's components with the corrected ceiling (expect a steeper rise with size than in 0.7.0); b, the genes one by one. Then each slide's `patch_sweep.png`, panel d, and the cohort's `patch_sweep_genes.tsv`: genes predicted relatively better with small patches on 3 of 3 slides, if any.
4. `texture_genes.png`: columns now ordered by type and radius.

**Package and send** (on wimbledon, then from the laptop):

```bash
cd $TP/runs/four_samples
tar czf tp_v071_crc.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v071 results_v071_thin1000 tp_crc071_*.log run_v071.sbatch samplesheet.csv
ls -lh tp_v071_crc.tgz
```

From a terminal on the laptop: `scp miguel@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v071_crc.tgz ~/`.

## 17. Colorectal cancer with tileparity 0.7.3: the patch sweep and the canonical correlation alone

Only the new patch sweep (0.7.2-0.7.3) and the canonical correlation (0.7.3), in the same folder as sections 15 and 16, reusing their cache: the image preparation, fastLBP, UNI2-h and the expression are taken from `work/`, and only `UNI2H_CELLS` (UNI2-h tokens per 8 µm cell, GPU, a few minutes), the sweep (3 Visium HD slides side by side), the canonical correlation (all 4 slides, a few minutes each) and their cohort summaries run. The clustering is not run (no `--cluster`), so nothing of `results_v071` is redone or overwritten. Do not start it while another run of this folder is still running (`squeue -u $USER` must be empty).

```bash
source $HOME/tileparity/env.sh
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.7.3: ..." or later
cd $TP/runs/four_samples
squeue -u $USER                                  # empty: nothing of this folder is running
cat > run_v073.sbatch <<'EOF_SBATCH'
#!/bin/bash
#SBATCH --job-name=tp_073
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
set -e
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
nextflow run $TP/tileparity -profile conda,gpu -c job.config --input samplesheet.csv -w work \
    --max_cpus 32 --max_memory 120.GB --max_time 24.h \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 \
    --lbp_channels rgb,rgb_he,he,h,e \
    --patch_sweep --cca --skip_anndata --skip_spe \
    --outdir results_v073 -resume
EOF_SBATCH
sbatch run_v073.sbatch
squeue -u $USER                                  # ONE job
tail -n 15 tp_073_<job number>.log              # now and then; the job ends when squeue shows nothing
sacct -j <job number> --format=JobID,State,Elapsed,MaxRSS
```

The options before `--patch_sweep` are those of sections 15 and 16 for the steps before the sweep (they decide whether the cache is used); the clustering's options are left out. In the log, `TILEPARITY_PREPARE`, `TILEPARITY_CHANNELS`, `FASTLBP_EXTRACT`, `UNI2H_EMBED` and `TILEPARITY_AGGREGATEST` must say `cached`; if one of them runs again, an option differs from the earlier runs (the run still works, only slower). Probably one to two hours.

**What to look at** (`results_v073/cohort/mpp0.5000/` first, then each slide's `cca/` and `patch_sweep/`):

0. `cohort_mpp0.5000.cca.png`: a, how many patterns UNI2-h and LBP share; b, where UNI2-h keeps gaining expression that LBP does not; c, the partial axes; d, the 'only' parts by subtraction against fitted directly (on the diagonal = the subtraction holds). Then each slide's `cca_maps.png` (where the 'UNI2-h beyond LBP' axes lie and their genes) and `cca_pc_maps.png`.
1. `cohort_mpp0.5000.patch_sweep.png`: a, LBP and UNI2-h at every size (do the LBP lines come close to the UNI2-h lines anywhere?); b and c, which radii carry the information at each size (do large radii help small patches?); d, only LBP / shared / only UNI2-h; e, genes for which LBP holds its own on every slide.
2. Each slide's `patch_sweep.json`, `at_tile_size`: `lbp_all` and `uni_tile` at 112 µm against `LBP_RGB` and `UNI2H_RGB` in `results_v071/.../relevance.tsv` (they should be close), and the same views' R² in `cca.json` (`r2_alone`).
3. `cohort_mpp0.5000.patch_sweep_genes_lbp_vs_uni.tsv`: genes with `slides_lbp_adds` = 3.

**Package and send** (on wimbledon, then from the laptop):

```bash
cd $TP/runs/four_samples
tar czf tp_v073.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v073 tp_073_*.log run_v073.sbatch samplesheet.csv
ls -lh tp_v073.tgz
```

From a terminal on the laptop: `scp miguel@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v073.tgz ~/`.

## 18. tileparity 0.7.4: everything again, by analysis, with the map

0.7.4 changes no method and no number of the earlier analyses (the patch sweep's tables are byte-identical to 0.7.3's on the same slide). It adds results in one folder per analysis (`1_prepare` ... `9_texture_genes`, `galleries`, with the sensitivity checks in `sensitivity/`), `index.html` at the top of every results folder (the map: pick a slide or the cohort, then an analysis), the canonical correlation at every patch size from 8 to 224 µm, and one column in the canonical correlation (`cv_least_squares`). Here everything of sections 16 and 17 runs again with 0.7.4 into one results folder (and its thinned twin), after the results of section 17 have been saved.

**1. Save the results of section 17** (the job must have ended):

```bash
source $HOME/tileparity/env.sh
cd $TP/runs/four_samples
squeue -u $USER                                  # empty: nothing of this folder is running
sacct -j <job number of tp_073> --format=JobID,State,Elapsed,MaxRSS   # COMPLETED
tail -n 5 tp_073_*.log                           # "tileparity finished: results in results_v073"
tar czf tp_v073.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v073 tp_073_*.log run_v073.sbatch samplesheet.csv
ls -lh tp_v073.tgz
```

From a terminal on the laptop: `scp miguel@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v073.tgz ~/` and `cd ~ && tar xzf tp_v073.tgz` (it makes `~/results_v073`).

**2. Update the code and draw the map of the earlier results** (a few seconds each; it reads their old folder names):

```bash
git -C $TP/tileparity pull
git -C $TP/tileparity log -1 --oneline          # "tileparity 0.7.4: ..." or later
for r in results_v070 results_v071 results_v073; do [ -d $r ] && python3 $TP/tileparity/bin/tp_index.py $r; done
```

To have the map of section 17's results on the laptop too: `scp miguel@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/results_v073/index.html ~/results_v073/` and open `~/results_v073/index.html` in the browser.

**3. Everything with 0.7.4**: the two runs of section 16 (all slides and analyses; then the counts thinned to 1,000 molecules per tile) with the patch sweep and the canonical correlation of section 17.

```bash
cat > run_v074.sbatch <<'EOF_SBATCH'
#!/bin/bash
#SBATCH --job-name=tp_074
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
set -e
source $HOME/tileparity/env.sh
cd $SLURM_SUBMIT_DIR
printf 'executor {\n    cpus = %s\n    memory = "%s MB"\n}\n' "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE" > job.config
nvidia-smi
COMMON="-profile conda,gpu -c job.config --input samplesheet.csv -w work \
    --max_cpus 32 --max_memory 120.GB --max_time 24.h \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin --uni2h_batch_size 64 \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap \
    --lbp_channels rgb,rgb_he,he,h,e \
    --cluster --redundancy --relevance --markers --texture_genes --cca"
nextflow run $TP/tileparity $COMMON --outdir results_v074 --patch_sweep -resume
nextflow run $TP/tileparity $COMMON --outdir results_v074_thin1000 --expression_thin_to 1000 \
    --cluster_gallery false --skip_anndata --skip_spe -resume
EOF_SBATCH
grep -c "results_v074" run_v074.sbatch          # 2
sbatch run_v074.sbatch
squeue -u $USER                                  # ONE job; submit only once
tail -n 15 tp_074_<job number>.log              # now and then; the job ends when squeue shows nothing
```

In the log of the first run, `TILEPARITY_PREPARE`, `TILEPARITY_CHANNELS`, `FASTLBP_EXTRACT`, `UNI2H_EMBED`, `TILEPARITY_AGGREGATEST` and `UNI2H_CELLS` must say `cached` (if one runs again, an option differs from the earlier runs: it still works, only slower). Because the version changed, the clustering step (4 slides), the patch sweep (3 Visium HD slides, the slowest step), the canonical correlation, the galleries, the exports, the QC page and the cohort summaries run again; the second run repeats the clustering step, the canonical correlation and their cohort summaries on thinned counts. Probably three to five hours in all. Each run ends with `tileparity: map of the results written to .../index.html`; if it says instead that the map was not written, run the command it gives. When the job has ended: `sacct -j <job number> --format=JobID,State,Elapsed,MaxRSS`.

**4. What to look at**: `results_v074/index.html` first. On its first page, which analysis exists for every slide (with the reason when one was not computed); then the cohort:

0. `8. Patch size and radius`: `patch_sweep_cca.png`. a, how alike UNI2-h and LBP are at each size (axis 1 above its null?); b, how many directions they share and how many each sees of the expression beyond the other; c, how much expression the 'UNI2-h beyond LBP' axes carry, from one cell (8 µm) to 224 µm; d, the 'only' parts by subtraction, on residuals and with least squares (where the solid line meets the light one, the subtraction is sound). Then `patch_sweep.png` and each slide's figures.
1. `7. Canonical correlation`: `cca.png`, and each slide's `cca.png` e with the least-squares bars.
2. `Cohort overview`: `report.html` and the key numbers; `4. Clustering` to `6. Relevance` and `9. Texture and genes` as in section 16. The numbers should equal those of `results_v071` (no method has changed since, and the seeds are the same): a difference is worth a look.
3. The same pages of `results_v074_thin1000/index.html`: what holds at the depth of the skin slides.

**5. Package and send**:

```bash
cd $TP/runs/four_samples
tar czf tp_v074.tgz --exclude='*.h5' --exclude='*.h5ad' --exclude='*.rds' --exclude='*.tif' \
    results_v074 results_v074_thin1000 tp_074_*.log run_v074.sbatch samplesheet.csv
ls -lh tp_v074.tgz
```

From a terminal on the laptop: `scp miguel@wimbledon.mls.uzh.ch:tileparity/runs/four_samples/tp_v074.tgz ~/`, `cd ~ && tar xzf tp_v074.tgz`, and open `results_v074/index.html` in the browser (all its links are relative, so it works from any folder).

## Route B: containers (Apptainer or Singularity)

If Apptainer or Singularity becomes available on the login node and the compute nodes, Nextflow can run on the login node and send every task to SLURM as its own job, each in the pipeline's container image (no environments to create):

```bash
cd $TP/runs/two_samples
nextflow run $TP/tileparity -profile uzh_rolandgarros,apptainer \
    --input samplesheet.csv --outdir results -w work \
    --uni2h_weights $TP/models/uni2h/pytorch_model.bin \
    --scales_mpp 0.5 --mask_compare --min_tissue_extract 0.3 --qc_umap
```

Run it in `tmux` on the login node (Nextflow must keep running while the jobs run). The jobs go to the default partition (`main`) and the UNI2-h job asks for `--gres=gpu:1`; `--slurm_queue`, `--slurm_gpu_queue` and `--slurm_gpu_options` change that. `conf/uzh_rolandgarros.config` sets the SLURM executor, the resource ceilings (64 CPUs, 400 GB, 72 h per task) and the GPU request; the images (`ghcr.io/miguelrosell/tileparity-{python,uni2h,r}:0.6.0`) are public and pulled once into `~/.cache/tileparity/apptainer`. The same profile also works with conda (`-profile uzh_rolandgarros,conda`) when the login node has conda and internet access.
