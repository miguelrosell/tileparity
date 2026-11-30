// Optional (--cca) - canonical correlation analysis of UNI2-h, LBP and the expression of one
// slide (set keep, the principal components of the clustering): the two image views axis by
// axis, the expression each axis carries, partial CCA (each view beyond the other) and the
// 'only' parts of the R2 partition computed two ways (tileparity_lib/canonical.py). Runs
// without --cluster.
process TILEPARITY_CANONICAL {
    tag "${meta.id}"
    label 'process_medium'

    conda "${projectDir}/containers/python/environment.yml"
    container "${params.container_python}"

    input:
    tuple val(meta), path(files)

    output:
    tuple val(meta), path("${prefix}.cca{.tsv,_parts.tsv,_genes.tsv,.json,.lineage.json}"), emit: tables
    tuple val(meta), path("${prefix}.cca_tiles.tsv.gz")                                      , emit: tiles
    tuple val(meta), path("${prefix}.cca*.png")                                              , optional: true, emit: figures
    path "versions.yml"                                                                      , emit: versions

    script:
    def args = task.ext.args ?: ''
    prefix = task.ext.prefix ?: "${meta.id}"
    """
    export MPLCONFIGDIR=\${PWD}/.mplconfig
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus}
    tp_canonical.py \\
        --input-dir . \\
        --prefix ${prefix} \\
        --process ${task.process} \\
        --pipeline-version ${workflow.manifest.version} \\
        ${args}

    tp_versions.py "${task.process}" scikit-learn numpy > versions.yml
    """

    stub:
    prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}.cca.tsv ${prefix}.cca_parts.tsv ${prefix}.cca_genes.tsv
    echo "" | gzip > ${prefix}.cca_tiles.tsv.gz
    echo '{}' > ${prefix}.cca.json
    echo '{"schema": "tileparity-lineage/1"}' > ${prefix}.cca.lineage.json
    echo '"${task.process}": {tileparity: stub}' > versions.yml
    """
}
