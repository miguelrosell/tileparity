// With --cca (independent of --cluster) - one task per scale: every slide's canonical
// correlation analysis gathered into tables and one figure, and the genes of the 'UNI2-h
// beyond LBP' axes that recur on several slides.
process TILEPARITY_CANONICAL_COHORT {
    tag "${meta.id}"
    label 'process_low'

    conda "${projectDir}/containers/python/environment.yml"
    container "${params.container_python}"

    input:
    tuple val(meta), path(files), val(samples_tsv)

    output:
    tuple val(meta), path("${meta.id}.cca{.tsv,_parts.tsv,_genes.tsv}"), optional: true, emit: tables
    tuple val(meta), path("${meta.id}.cca.png")                        , optional: true, emit: figure
    tuple val(meta), path("${meta.id}.cca_cohort.json")                , emit: summary
    tuple val(meta), path("${meta.id}.cca_cohort.lineage.json")        , optional: true, emit: lineage
    path "versions.yml"                                                , emit: versions

    script:
    """
    cat > samples.tsv <<'TILEPARITY_SAMPLES'
${samples_tsv}
TILEPARITY_SAMPLES
    tp_canonical_cohort.py \\
        --input-dir . \\
        --prefix ${meta.id} \\
        --samples samples.tsv \\
        --process ${task.process} \\
        --pipeline-version ${workflow.manifest.version}

    tp_versions.py "${task.process}" pandas pillow > versions.yml
    """

    stub:
    """
    echo '{}' > ${meta.id}.cca_cohort.json
    echo '{"schema": "tileparity-lineage/1"}' > ${meta.id}.cca_cohort.lineage.json
    echo '"${task.process}": {tileparity: stub}' > versions.yml
    """
}
