// Optional (--patch_sweep, Visium HD slides only) - what fastLBP and UNI2-h know about the
// expression as a function of the patch size, the LBP radius and the image context: LBP codes
// (every radius) and UNI2-h token vectors (UNI2H_CELLS) per 8 um cell, summed into patches of
// 8 to 224 um, expression from the 8 um bins summed the same way, with a split-half noise
// ceiling, for the expression's components and for a fixed list of genes one by one; and, at
// every size, the canonical correlation of UNI2-h, LBP and expression (tileparity_lib/patchsweep.py).
process TILEPARITY_PATCH_SWEEP {
    tag "${meta.id}"
    label 'process_high'

    conda "${projectDir}/containers/python/environment.yml"
    container "${params.container_python}"

    input:
    tuple val(meta), path(channels), path(channels_json), path(channels_lineage), path(tiles), path(prepare_json), path(spatial), path(uni2h_cells), path(uni2h_cells_lineage)

    output:
    tuple val(meta), path("${prefix}.patch_sweep{.tsv,_radius.tsv,_partition.tsv,_genes.tsv.gz,_genes_lbp_vs_uni.tsv.gz,_genes_small_vs_large.tsv,_cca.tsv,_cca_parts.tsv,.json,.lineage.json}"), emit: tables
    tuple val(meta), path("${prefix}.patch_sweep*.png")                    , optional: true, emit: figure
    tuple val(meta), path("${prefix}.patch_sweep.lineage.json")            , emit: lineage
    path "versions.yml"                                                    , emit: versions

    script:
    def args = task.ext.args ?: ''
    prefix = task.ext.prefix ?: "${meta.id}"
    def uni_args = uni2h_cells ? "--uni2h-cells ${uni2h_cells} --lineage-parent ${uni2h_cells_lineage}" : ''
    """
    export NUMBA_CACHE_DIR=\${PWD}/.numba_cache
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus}
    tp_patch_sweep.py \\
        --channels-image ${channels} \\
        --channels-json ${channels_json} \\
        --tiles ${tiles} \\
        --prepare-json ${prepare_json} \\
        --spatial ${spatial} \\
        --prefix ${prefix} \\
        --ncpus ${task.cpus} \\
        --process ${task.process} \\
        --pipeline-version ${workflow.manifest.version} \\
        --lineage-parent ${channels_lineage} \\
        ${uni_args} \\
        ${args}

    tp_versions.py "${task.process}" fastlbp scikit-learn > versions.yml
    """

    stub:
    prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}.patch_sweep.tsv ${prefix}.patch_sweep_radius.tsv ${prefix}.patch_sweep_partition.tsv ${prefix}.patch_sweep_genes_small_vs_large.tsv
    touch ${prefix}.patch_sweep_cca.tsv ${prefix}.patch_sweep_cca_parts.tsv
    echo "" | gzip > ${prefix}.patch_sweep_genes.tsv.gz
    echo "" | gzip > ${prefix}.patch_sweep_genes_lbp_vs_uni.tsv.gz
    echo '{}' > ${prefix}.patch_sweep.json
    echo '{"schema": "tileparity-lineage/1"}' > ${prefix}.patch_sweep.lineage.json
    echo '"${task.process}": {tileparity: stub}' > versions.yml
    """
}
