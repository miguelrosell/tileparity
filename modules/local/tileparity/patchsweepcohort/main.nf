// With --patch_sweep (independent of --cluster) - one task per scale: every Visium HD slide's
// patch sweep gathered into tables and figures (mean of the slides per descriptor, radius
// and part of the LBP against UNI2-h partition; genes for which LBP holds its own on every
// slide; the canonical correlation at every size).
process TILEPARITY_PATCH_SWEEP_COHORT {
    tag "${meta.id}"
    label 'process_low'

    conda "${projectDir}/containers/python/environment.yml"
    container "${params.container_python}"

    input:
    tuple val(meta), path(files), val(samples_tsv)

    output:
    tuple val(meta), path("${meta.id}.patch_sweep{.tsv,_mean.tsv,_radius.tsv,_partition.tsv,_genes_lbp_vs_uni.tsv,_genes_small_vs_large.tsv,_cca.tsv,_cca_parts.tsv}"), optional: true, emit: tables
    tuple val(meta), path("${meta.id}.patch_sweep{,_cca}.png")                       , optional: true, emit: figure
    tuple val(meta), path("${meta.id}.patch_sweep_cohort.json")                      , emit: summary
    tuple val(meta), path("${meta.id}.patch_sweep_cohort.lineage.json")              , optional: true, emit: lineage
    path "versions.yml"                                                              , emit: versions

    script:
    """
    cat > samples.tsv <<'TILEPARITY_SAMPLES'
${samples_tsv}
TILEPARITY_SAMPLES
    tp_patch_sweep_cohort.py \\
        --input-dir . \\
        --prefix ${meta.id} \\
        --samples samples.tsv \\
        --process ${task.process} \\
        --pipeline-version ${workflow.manifest.version}

    tp_versions.py "${task.process}" pandas pillow > versions.yml
    """

    stub:
    """
    echo '{}' > ${meta.id}.patch_sweep_cohort.json
    echo '{"schema": "tileparity-lineage/1"}' > ${meta.id}.patch_sweep_cohort.lineage.json
    echo '"${task.process}": {tileparity: stub}' > versions.yml
    """
}
