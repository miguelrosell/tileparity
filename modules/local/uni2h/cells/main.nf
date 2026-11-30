// Optional (--patch_sweep with --patch_sweep_uni2h, Visium HD slides only) - UNI2-h at the
// scale of the patch sweep: every kept tile through UNI2-h as in Process 2a, its 16 x 16 patch
// tokens (14 px) pooled onto the sweep's 8 um cells (area-weighted mean), and its class token.
process UNI2H_CELLS {
    tag "${meta.id}"
    label 'process_gpu'

    conda "${projectDir}/containers/uni2h/environment.yml"
    container "${params.container_uni2h}"

    input:
    tuple val(meta), path(image), path(tiles), path(prepare_json), path(lineage)
    path weights

    output:
    tuple val(meta), path("${prefix}.uni2h_cells.h5"), path("${prefix}.uni2h_cells.lineage.json"), emit: cells
    path "versions.yml"                                                                          , emit: versions

    script:
    def args = task.ext.args ?: ''
    prefix = task.ext.prefix ?: "${meta.id}"
    def weights_arg = weights ? "--weights ${weights}" : ''
    def workers = Math.max(0, (task.cpus as int) - 1)
    """
    export VIPS_CONCURRENCY=1
    export HF_HOME=\${PWD}/.hf_home
    tp_uni2h_cells.py \\
        --image ${image} \\
        --tiles ${tiles} \\
        --prepare-json ${prepare_json} \\
        --prefix ${prefix} \\
        --num-workers ${workers} \\
        --process ${task.process} \\
        --lineage-parent ${lineage} \\
        ${weights_arg} \\
        ${args}

    tp_versions.py "${task.process}" torch timm pyvips > versions.yml
    """

    stub:
    prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}.uni2h_cells.h5
    echo '{"schema": "tileparity-lineage/1"}' > ${prefix}.uni2h_cells.lineage.json
    echo '"${task.process}": {tileparity: stub}' > versions.yml
    """
}
