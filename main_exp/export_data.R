# Export the data for the main experiment (all geneEXPLORE genes, one fixed patient-grouped split).
#
# Reuses geneEXPLORER's preprocessed data and logic (same as DeepMethyGene/prepare_data.R):
#   - BRCA.data.Rdata: data$gene.exp (log2 RSEM, genes x samples), data$meth (M-values, already
#     imputed, probes x samples), data$meth.range (hg19 probe coordinates)
#   - gene list = gene.list2 (hg19_promoter.txt ∩ expression rows ∩ names(probe.per.promoter))
#   - patient-grouped 10-fold ids (set.seed(1234)); split: folds 1-7 train, 8 val, 9-10 test
#
# Usage (from main_exp/):  Rscript export_data.R
# Writes data/:
#   Y.f32        samples x targets float32 (row-major), expression of every target
#   targets.csv  one row per column of Y.f32 (see "multi-row genes" below)
#   genes.csv    the 13,982 geneEXPLORE genes (one row each) and their target columns
#   meth.f32     samples x probes float32 (row-major), ALL 395,505 probes of data$meth (M-values)
#   probes.csv   one row per column of meth.f32 (probe id, hg19 chr/pos, column in DeepMethyGene's meth.f32)
#   samples.csv  sample.id, patient.id, sample_type, foldid, split, purity (CPE; NA if unscored)
#   shapes.txt   matrix shapes
#
# Multi-row genes: 6 of the 13,982 genes (CFAP47, CRAMP1, SYNE3, SZT2, UQCC2, WASHC2C) have two
# expression rows (Xena maps two different transcripts/IDs to the same symbol; row correlations
# 0.22-0.81). geneEXPLORE fits every row and reports the max CV R2. We keep every row as its own
# target (13,988 targets; the second row gets the suffix "__2") so nothing is decided here. The
# Python heads report per-target results and a per-gene summary where, for these 6 genes, the
# row with the higher *validation* R2 is kept (geneEXPLORE's max-over-rows rule without looking
# at the test set).

suppressMessages({library(GenomicRanges)})
ge.dir <- "../geneEXPLORER"
dmg.dir <- "../DeepMethyGene/data"
out.dir <- "data"
dir.create(out.dir, showWarnings=FALSE)
study <- "BRCA"
t0 <- Sys.time()

load(file.path(ge.dir, paste(study, ".data.Rdata", sep="")))
load(file.path(ge.dir, paste("probe.per.promoter_", study, ".Rdata", sep="")))
sample.id <- colnames(data$meth)
stopifnot(identical(sample.id, colnames(data$gene.exp)), !anyNA(data$meth), !anyNA(data$gene.exp))
patient.id <- substr(sample.id, 1, 12)

# ---- folds: identical code and seed to the geneEXPLORE CV script ----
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
stopifnot(all(tapply(split, patient.id, function(s) length(unique(s))) == 1))  # no patient spans splits

# ---- CPE purity (first 15 chars of Sample.ID, as in the geneEXPLORE purity split) ----
purity.tab <- read.csv(file.path(ge.dir, paste("purity_CPE_", study, ".csv", sep="")), stringsAsFactors=FALSE)
purity <- purity.tab$CPE[match(sample.id, substr(purity.tab$Sample.ID, 1, 15))]
sample.type <- substr(sample.id, 14, 15)
samples <- data.frame(sample.id=sample.id, patient.id=patient.id, sample_type=sample.type,
                      foldid=foldid, split=split, purity=purity)
print(table(split, sample.type))
cat("purity available:\n"); print(table(split, has.purity=!is.na(purity)))

# consistency with DeepMethyGene's export
dmg.samples <- read.csv(file.path(dmg.dir, "samples.csv"), stringsAsFactors=FALSE)
stopifnot(identical(dmg.samples$sample.id, sample.id), identical(as.integer(dmg.samples$foldid), as.integer(foldid)),
          identical(dmg.samples$split, split))
write.csv(samples, file.path(out.dir, "samples.csv"), row.names=FALSE)

# ---- gene list (gene.list2) and targets ----
promoter <- read.delim(file.path(ge.dir, "hg19_promoter.txt"))
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end),
                          strand = promoter$strand, gene.name = promoter$gene.name)
gene.lists <- promoter.range$gene.name[promoter.range$gene.name %in% rownames(data$gene.exp)]
gene.list2 <- gene.lists[gene.lists %in% names(probe.per.promoter)]
stopifnot(!anyDuplicated(gene.list2))
cat(length(gene.list2), "geneEXPLORE genes\n")
ref <- read.csv(file.path(ge.dir, "purity_baseline_R2_per_gene.csv"), stringsAsFactors=FALSE)
stopifnot(setequal(ref$gene, gene.list2))

rows.of <- split(seq_len(nrow(data$gene.exp)), rownames(data$gene.exp))[gene.list2]
n.rows <- lengths(rows.of)
cat("genes with >1 expression row:", paste(names(n.rows)[n.rows > 1], collapse=", "), "\n")
expr.row <- unlist(rows.of, use.names=FALSE)
t.gene <- rep(gene.list2, n.rows)
t.rank <- unlist(lapply(n.rows, seq_len), use.names=FALSE)
t.name <- ifelse(t.rank == 1, t.gene, paste0(t.gene, "__", t.rank))
prom <- promoter.range[match(t.gene, promoter.range$gene.name)]
dmg.genes <- read.csv(file.path(dmg.dir, "genes.csv"), stringsAsFactors=FALSE)$gene
targets <- data.frame(col=seq_along(t.name) - 1L, target=t.name, gene=t.gene, row_in_gene=t.rank,
                      n_rows=rep(n.rows, n.rows), expr_row=expr.row,
                      chr=as.character(seqnames(prom)), tss_start=start(prom), strand=as.character(strand(prom)),
                      in_dmg500=t.gene %in% dmg.genes)
write.csv(targets, file.path(out.dir, "targets.csv"), row.names=FALSE)
genes <- data.frame(gene=gene.list2, n_rows=n.rows, first_col=match(gene.list2, t.gene) - 1L,
                    in_dmg500=gene.list2 %in% dmg.genes,
                    geneEXPLORE_R2_10fold=ref$enet_R2_random_873samples[match(gene.list2, ref$gene)])
write.csv(genes, file.path(out.dir, "genes.csv"), row.names=FALSE)

# Y.f32: data$gene.exp[rows, ] is targets x samples column-major == samples x targets row-major
E <- data$gene.exp[expr.row, , drop=FALSE]
con <- file(file.path(out.dir, "Y.f32"), "wb"); writeBin(as.vector(E), con, size=4); close(con)
# DMG expr.csv check (same values for its 500 genes)
dmg.expr <- read.csv(file.path(dmg.dir, "expr.csv"), check.names=FALSE)
stopifnot(identical(dmg.expr$sample.id, sample.id))
stopifnot(max(abs(as.matrix(dmg.expr[, -1]) - t(E[match(colnames(dmg.expr)[-1], t.name), ]))) < 1e-6)
rm(E, dmg.expr); invisible(gc())

# ---- methylation: all probes, written one sample at a time (bounded memory) ----
n.probe <- nrow(data$meth)
con <- file(file.path(out.dir, "meth.f32"), "wb")
for (j in seq_along(sample.id)) writeBin(as.numeric(data$meth[, j]), con, size=4)
close(con)

# DeepMethyGene's meth.f32 holds only the probes within +-10 Mb of its 500 genes (sorted indices).
dmg.probe.ids <- lapply(dmg.genes, function(g) {
  p1 <- promoter.range[promoter.range$gene.name == g]
  candi <- GRanges(seqnames=seqnames(p1), IRanges(start=start(ranges(p1)) - 1e7, end=end(ranges(p1)) + 1e7))
  unique(queryHits(findOverlaps(data$meth.range, candi)))
})
used <- sort(unique(unlist(dmg.probe.ids)))
dmg.shape <- readLines(file.path(dmg.dir, "meth.shape"))
n.dmg <- as.integer(sub("n_probes ", "", dmg.shape[2]))
stopifnot(length(used) == n.dmg)
dmg.col <- rep(-1L, n.probe); dmg.col[used] <- seq_along(used) - 1L
# spot-check DMG column order against data$meth for a few samples
con <- file(file.path(dmg.dir, "meth.f32"), "rb")
for (j in c(1L, 437L, 873L)) {
  seek(con, (j - 1) * n.dmg * 4)
  v <- readBin(con, "numeric", n=n.dmg, size=4)
  stopifnot(max(abs(v - data$meth[used, j])) < 1e-4)
}
close(con)
cat("DeepMethyGene meth.f32 column order verified (", n.dmg, "of", n.probe, "probes)\n")
probes <- data.frame(col=seq_len(n.probe) - 1L, probe=rownames(data$meth),
                     chr=as.character(seqnames(data$meth.range)), pos=start(data$meth.range),
                     strand=as.character(strand(data$meth.range)), dmg_col=dmg.col)
stopifnot(identical(probes$probe, names(data$meth.range)) || identical(probes$probe, data$meth.range$name))
write.csv(probes, file.path(out.dir, "probes.csv"), row.names=FALSE)

# spot-check our own meth.f32 / Y.f32
con <- file(file.path(out.dir, "meth.f32"), "rb"); seek(con, 500 * n.probe * 4)
stopifnot(max(abs(readBin(con, "numeric", n=n.probe, size=4) - data$meth[, 501])) < 1e-4); close(con)

writeLines(c(paste("n_samples", length(sample.id)), paste("n_probes", n.probe),
             paste("n_targets", length(t.name)), paste("n_genes", length(gene.list2))),
           file.path(out.dir, "shapes.txt"))
cat("done in", format(Sys.time() - t0), "\n")
