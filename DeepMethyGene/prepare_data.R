# Export a gene subset for DeepMethyGene from the geneEXPLORER preprocessing.
#
# Reuses geneEXPLORER's outputs and logic instead of DeepMethyGene's own (broken) data scripts:
#   - BRCA.data.Rdata / probe.per.promoter_BRCA.Rdata (geneEXPLORER data.processing(): M-values,
#     imputation, expression filtering, 450K probe coordinates)
#   - gene list (gene.list2), +-10 Mb probe window (findOverlaps), and the patient-grouped
#     10-fold assignment (set.seed(1234)) exactly as in the geneEXPLORER training script.
# The 10 geneEXPLORER folds are turned into one fixed split: folds 1-7 train, 8 val, 9-10 test.
#
# Usage (from DeepMethyGene/):  Rscript prepare_data.R [n_genes=500] [seed=2026]
# Writes data/: meth.f32 (samples x probes, float32), probe_idx.i32 (per-gene probe columns,
# concatenated), genes.csv, expr.csv (samples x genes), samples.csv (split assignment).

suppressMessages({library(GenomicRanges)})
args <- commandArgs(trailingOnly=TRUE)
n.genes <- if (length(args) >= 1) as.integer(args[1]) else 500L
gene.seed <- if (length(args) >= 2) as.integer(args[2]) else 2026L
ge.dir <- "../geneEXPLORER"
out.dir <- "data"
dir.create(out.dir, showWarnings=FALSE)
study <- "BRCA"

load(file.path(ge.dir, paste(study, ".data.Rdata", sep="")))
load(file.path(ge.dir, paste("probe.per.promoter_", study, ".Rdata", sep="")))
sample.id <- colnames(data$meth)
patient.id <- substr(sample.id, 1, 12)

# ---- geneEXPLORER: patient-grouped 10-fold ids (same seed and code as the CV script) ----
nfolds <- 10
dup.tf <- duplicated(patient.id) | duplicated(patient.id, fromLast=TRUE)
dup.unique.id <- unique(patient.id[dup.tf])
set.seed(1234)
sam1 <- sample(rep(seq(nfolds), length = length(dup.unique.id)))
dup.unique.foldid <- data.frame(patient.id=dup.unique.id, foldid=sam1)
sam2 <- sample(rep(nfolds:1, length = sum(!dup.tf)))
rest.foldid <- data.frame(patient.id=patient.id[!dup.tf], foldid=sam2)
mergy.foldid <- rbind(dup.unique.foldid, rest.foldid)
foldid <- mergy.foldid[match(patient.id, mergy.foldid$patient.id), "foldid"]
split <- ifelse(foldid <= 7, "train", ifelse(foldid == 8, "val", "test"))
print(table(split, sample.type=substr(sample.id, 14, 15)))

# ---- geneEXPLORER: gene list ----
promoter <- read.delim(file.path(ge.dir, "hg19_promoter.txt"))
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end),
                          strand = promoter$strand, gene.name = promoter$gene.name)
gene.lists <- promoter.range$gene.name[promoter.range$gene.name %in% rownames(data$gene.exp)]
gene.list2 <- gene.lists[gene.lists %in% names(probe.per.promoter)]

# Keep genes with one promoter and one expression row (the 6 multi-row genes need geneEXPLORER's
# max-over-rows rule, which DeepMethyGene's code does not implement correctly).
n.prom <- table(promoter$gene.name)[gene.list2]
n.expr <- table(rownames(data$gene.exp))[gene.list2]
eligible <- unique(gene.list2[n.prom == 1 & n.expr == 1])
cat(length(gene.list2), "geneEXPLORER genes,", length(eligible), "eligible\n")
set.seed(gene.seed)
genes <- sample(eligible, n.genes)
genes <- gene.list2[gene.list2 %in% genes]  # keep geneEXPLORER order

# ---- geneEXPLORER: +-10 Mb probe window per gene ----
enhancer.range <- 1e7
probe.ids <- lapply(genes, function(g) {
  promoter.range1 <- promoter.range[promoter.range$gene.name == g]
  candi <- GRanges(seqnames=seqnames(promoter.range1),
                   IRanges(start=start(ranges(promoter.range1)) - enhancer.range,
                           end=end(ranges(promoter.range1)) + enhancer.range))
  unique(queryHits(findOverlaps(data$meth.range, candi)))
})
used <- sort(unique(unlist(probe.ids)))
col.of <- integer(nrow(data$meth)); col.of[used] <- seq_along(used) - 1L   # 0-based column in meth.f32
n.probes <- lengths(probe.ids)
cat("probes per gene:\n"); print(quantile(n.probes, c(0, .1, .5, .9, 1)))

# meth.f32: row-major samples x probes (column-major probes x samples in R is the same bytes)
m <- as.matrix(data$meth[used, ])
storage.mode(m) <- "double"
con <- file(file.path(out.dir, "meth.f32"), "wb"); writeBin(as.vector(m), con, size=4); close(con)
con <- file(file.path(out.dir, "probe_idx.i32"), "wb"); writeBin(unlist(lapply(probe.ids, function(p) col.of[p])), con, size=4); close(con)

expr <- t(data$gene.exp[genes, , drop=FALSE])
stopifnot(identical(rownames(expr), sample.id))
write.csv(data.frame(sample.id=sample.id, expr, check.names=FALSE), file.path(out.dir, "expr.csv"), row.names=FALSE)
write.csv(data.frame(gene=genes, n_probes=n.probes, offset=c(0, cumsum(n.probes)[-length(n.probes)]),
                     chr=as.character(seqnames(promoter.range[match(genes, promoter.range$gene.name)]))),
          file.path(out.dir, "genes.csv"), row.names=FALSE)
write.csv(data.frame(sample.id=sample.id, patient.id=patient.id, foldid=foldid, split=split),
          file.path(out.dir, "samples.csv"), row.names=FALSE)
writeLines(c(paste("n_samples", ncol(m)), paste("n_probes", nrow(m))), file.path(out.dir, "meth.shape"))
cat("wrote", length(genes), "genes,", length(used), "probes x", ncol(m), "samples to", out.dir, "\n")
