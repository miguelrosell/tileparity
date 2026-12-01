#!/usr/bin/env nextflow
/*
 * tileparity - harmonised H&E tiling so that UNI2-h embeddings, fastLBP texture
 * histograms and spatial-transcriptomics counts all describe the same tiles.
 *
 * https://github.com/miguelrosell/tileparity
 */

include { TILEPARITY_PIPELINE } from './workflows/tileparity'

workflow {
    TILEPARITY_PIPELINE()

    // Registered inside the workflow block and written as a function call, so that it is
    // valid in both the classic and the strict (Nextflow >= 25.10) syntax.
    workflow.onComplete { completionMessage() }
}

def completionMessage() {
    if (workflow.success) {
        log.info("tileparity finished: results in ${params.outdir}")
    } else {
        log.error("tileparity failed: see ${workflow.launchDir}/.nextflow.log and the work directory of the failing task")
    }
    if (params.results_map) {
        resultsMap(workflow.success ? '' : 'This run failed: the page shows what had been published when it stopped.')
    }
}

// The map of the results: index.html at the top of --outdir, written by bin/tp_index.py
// (Python 3 and its standard library only, run on this machine, outside the containers).
// Files may still be being published when the workflow completes, so it first waits until
// the results folder has not changed for 20 s (at most 30 min). It never fails the run: if
// the page cannot be written, the log says how to write it by hand.
def resultsMap(String note) {
    def outdir = file(params.outdir.toString()).toString()
    def manual = "python3 ${projectDir}/bin/tp_index.py ${outdir}"
    try {
        def cmd = ['python3', "${projectDir}/bin/tp_index.py".toString(), outdir, '--wait', '1800', '--stable', '20']
        if (note) {
            cmd += ['--note', note]
        }
        // Nextflow writes its report, timeline and graph of the run after this handler: linked anyway
        cmd += ['execution_report', 'execution_timeline', 'pipeline_dag'].collectMany { name ->
            ['--expect', "pipeline_info/${name}_${params.trace_report_suffix}.html".toString()]
        }
        def proc = cmd.execute()
        def out = new StringBuilder()
        def err = new StringBuilder()
        proc.waitForProcessOutput(out, err)
        if (proc.exitValue() == 0) {
            log.info(out.toString().trim())
        } else {
            log.warn("The map of the results (index.html) was not written: ${err.toString().trim()}. Write it with: ${manual}")
        }
    } catch (Exception e) {
        log.warn("The map of the results (index.html) was not written (${e.message}). Write it with: ${manual}")
    }
}
