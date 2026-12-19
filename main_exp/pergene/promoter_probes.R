# Per-gene promoter probes (geneEXPLORE's probe.per.promoter: 450K probes in the 2 kb promoter)
# with Illumina 450K CpG-island annotation. Output: main_exp/pergene/promoter_probes.tsv
# (gene, probe, relation_to_island, ucsc_refgene_group). Run from repo root.
suppressMessages({library(GenomicRanges); library(IlluminaHumanMethylation450kanno.ilmn12.hg19)})
load("geneEXPLORER/probe.per.promoter_BRCA.Rdata")
ann <- as.data.frame(getAnnotation(IlluminaHumanMethylation450kanno.ilmn12.hg19))
genes <- read.csv("main_exp/data/genes.csv")$gene
rows <- lapply(genes, function(g) {
  p <- unique(unlist(lapply(probe.per.promoter[names(probe.per.promoter) == g], function(gr) mcols(gr)$name)))
  if (!length(p)) return(NULL)
  data.frame(gene=g, probe=p, relation_to_island=ann[p, "Relation_to_Island"])
})
out <- do.call(rbind, rows)
write.table(out, "main_exp/pergene/promoter_probes.tsv", sep="\t", quote=FALSE, row.names=FALSE)
cat(length(unique(out$gene)), "genes,", nrow(out), "gene-probe rows\n"); print(table(out$relation_to_island))
