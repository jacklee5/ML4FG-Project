# Baseline: predict each gene's expression from CPE tumor purity alone (simple linear regression, y ~ purity).
# Same 776 scored primary tumors and same CV schemes as the main script's "tumor" and "purity" runs:
#   random = authors' patient-grouped random 10-fold CV (seed 1234), purity = 10 contiguous purity bins.
# R^2 = squared correlation of out-of-fold predictions with observed expression (the authors' metric),
# plus per-bin R^2 within each purity bin. Output: purity_baseline_BRCA.Rdata
study <- "BRCA"
load(paste(study, ".data.Rdata", sep=""))
load(paste("probe.per.promoter_", study, ".Rdata", sep=""))
suppressMessages(library(GenomicRanges))

sample.id <- colnames(data$gene.exp)
pur.tab <- read.csv(paste("purity_CPE_", study, ".csv", sep=""), stringsAsFactors=FALSE)
purity <- pur.tab$CPE[match(sample.id, substr(pur.tab$Sample.ID, 1, 15))]
keep <- substr(sample.id, 14, 15) == "01" & !is.na(purity)
Y <- data$gene.exp[, keep, drop=FALSE]; purity <- purity[keep]; patient.id <- substr(sample.id[keep], 1, 12)
rm(data); invisible(gc())
stopifnot(!any(duplicated(patient.id)))

# same gene list as the main script
promoter <- read.delim("hg19_promoter.txt")
genes <- promoter$gene.name[promoter$gene.name %in% rownames(Y)]
genes <- unique(genes[genes %in% names(probe.per.promoter)])
Y <- Y[genes, , drop=FALSE]
cat("baseline:", length(genes), "genes x", ncol(Y), "tumors\n")

# folds, reproducing the main script exactly (no duplicated patients among these tumors)
nfolds <- 10
set.seed(1234)
sam1 <- sample(rep(seq(nfolds), length=0))
random.foldid <- sample(rep(nfolds:1, length=length(patient.id)))
purity.foldid <- ceiling(rank(purity, ties.method="first") * nfolds / length(purity))

# out-of-fold predictions for all genes at once: one regression on purity per fold
cv.pred <- function(foldid) {
  P <- matrix(NA_real_, nrow(Y), ncol(Y), dimnames=dimnames(Y))
  for (f in seq_len(nfolds)) {
    tr <- foldid != f; x <- purity[tr]
    xc <- x - mean(x)
    b <- (Y[, tr] - rowMeans(Y[, tr])) %*% xc / sum(xc^2)       # slope per gene
    a <- rowMeans(Y[, tr]) - b * mean(x)                          # intercept per gene
    P[, !tr] <- a[, 1] + outer(b[, 1], purity[!tr])
  }
  P
}
r2 <- function(p, y) if (var(p) == 0 || var(y) == 0) 0 else cor(p, y)^2
score <- function(P) {
  pooled <- sapply(seq_len(nrow(Y)), function(g) r2(P[g, ], Y[g, ]))
  within <- t(sapply(seq_len(nrow(Y)), function(g)
    sapply(seq_len(nfolds), function(f) { i <- purity.foldid == f; r2(P[g, i], Y[g, i]) })))
  dimnames(within) <- list(rownames(Y), paste0("bin", 1:nfolds))
  list(R2=setNames(pooled, rownames(Y)), fold.R2=within)
}
base.random <- score(cv.pred(random.foldid))
base.purity <- score(cv.pred(purity.foldid))
in.sample.cor <- apply(Y, 1, cor, purity)    # plain correlation of expression with purity (sign = direction)

cat("random folds: mean R2", round(mean(base.random$R2), 3), " within-bin", round(mean(base.random$fold.R2), 3), "\n")
cat("purity folds: mean R2", round(mean(base.purity$R2), 3), " within-bin", round(mean(base.purity$fold.R2), 3), "\n")
save(base.random, base.purity, in.sample.cor, purity, purity.foldid, file=paste("purity_baseline_", study, ".Rdata", sep=""))
