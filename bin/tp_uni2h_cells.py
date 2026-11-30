#!/usr/bin/env python3
"""Optional (--patch_sweep with --patch_sweep_uni2h, Visium HD only): UNI2-h at the scale of
the patch sweep. Every kept tile goes through UNI2-h exactly as in Process 2a (224 px, no
resize, ImageNet normalisation); instead of keeping only the class token, the 16 x 16 patch
tokens of 14 px (output of the last block, after the final layer norm) are pooled onto the
sweep's square cells of --cell-um (default 8 um = 16 px at 0.5 um/px): each cell gets the
area-weighted mean of the tokens it overlaps. Each token has attended to the whole tile, so a
cell's vector describes the cell in the context of its 112 um tile. The class token of every
tile is stored too (the vector of Process 2a)."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from tileparity_lib import features, lineage, uni2h  # noqa: E402
from tileparity_lib.tiling import read_tiles  # noqa: E402

log = logging.getLogger("tp_uni2h_cells")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="resampled RGB image from Process 1")
    ap.add_argument("--tiles", required=True, help="tile table from Process 1 (the kept tiles are used)")
    ap.add_argument("--prepare-json", required=True, help="report of Process 1 (scale in um per pixel)")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--cell-um", type=float, default=8.0)
    ap.add_argument("--weights", default=None, help="UNI2-h pytorch_model.bin (otherwise downloaded from the hub)")
    ap.add_argument("--test-mode", action="store_true", help="1-block random model, for pipeline tests only")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    lineage.add_cli(ap)
    args = ap.parse_args(argv)
    out = f"{args.prefix}.uni2h_cells.h5"
    prep = json.loads(Path(args.prepare_json).read_text())
    mpp = float(prep["mpp_target"])
    tiles = read_tiles(args.tiles, subset="keep")
    cell_px = args.cell_um / mpp
    attrs = {"cell_um": args.cell_um, "mpp": mpp, "token_px": uni2h.TOKEN_PX,
             "pooling": "area-weighted mean of the 14 px patch tokens that overlap the cell",
             "tokens": "output of the last block after the final layer norm (forward_features); class token = row 0",
             "cell_order": "tile by tile (kept tiles, in the order of the tile table), row-major inside a tile"}
    str_dt = h5py.string_dtype(encoding="utf-8")
    T = int(tiles["tile_px"].iloc[0]) if len(tiles) else 224
    status = "computed"
    if not len(tiles):
        status = "not computed: no kept tiles"
    elif T != 224:
        status = f"not computed: UNI2-h needs 224 px tiles, not {T}"
    elif abs(cell_px - round(cell_px)) > 1e-6 or 224 % round(cell_px):
        status = f"not computed: a cell of {args.cell_um:g} um is {cell_px:g} px, not a whole divisor of 224 px"
    with h5py.File(out, "w") as h5:
        h5.create_dataset("tile_id", data=np.asarray(tiles["tile_id"].to_numpy(dtype=object), dtype=object), dtype=str_dt)
        if status == "computed":
            cell_px = int(round(cell_px))
            k = 224 // cell_px
            n = len(tiles)
            cells = h5.create_dataset("cells", shape=(n * k * k, uni2h.EMBED_DIM), dtype="float16",
                                      chunks=(k * k, uni2h.EMBED_DIM))
            cls = h5.create_dataset("cls", shape=(n, uni2h.EMBED_DIM), dtype="float32")

            def write_batch(start, c, t):
                cells[start * k * k:(start + len(t)) * k * k] = c.astype(np.float16)
                cls[start:start + len(t)] = t

            model, source = uni2h.build_model(args.weights, args.test_mode)
            if args.test_mode:
                logging.warning("TEST MODE: tokens come from a random 1-block network, not UNI2-h")
            log.info("%s: UNI2-h tokens of %d kept tiles pooled onto %d x %d cells of %d px", args.prefix, n, k, k, cell_px)
            info = uni2h.embed_cells(args.image, tiles, model, cell_px, write_batch, device=args.device,
                                     precision=args.precision, batch_size=args.batch_size, num_workers=args.num_workers)
            attrs.update(info)
            attrs.update({"model_source": source, "cell_px": cell_px, "cells_per_tile_side": k})
            if args.weights:
                attrs["weights_sha256"] = uni2h.sha256(args.weights)
        attrs["status"] = status
        for key, v in attrs.items():
            h5.attrs[key] = features._attr(v)
    log.info("%s: %s", args.prefix, status)
    lineage.write(f"{args.prefix}.uni2h_cells.lineage.json", lineage.build(
        "uni2h_cells", args.process or "UNI2H_CELLS", Path(args.prefix).name,
        parameters={k: v for k, v in vars(args).items() if k != "lineage_parent"} | {"status": status},
        inputs={"image": args.image, "tiles": args.tiles}, outputs={"cells": out},
        parents=args.lineage_parent, packages=["torch", "timm", "pyvips", "h5py", "numpy"]))


if __name__ == "__main__":
    from tileparity_lib import setup_logging

    setup_logging()
    main()
