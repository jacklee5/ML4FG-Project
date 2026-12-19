# Fair geneEXPLORE (elastic net) refit on DeepMethyGene's fixed split, for the 100 DMG genes.
#
# Protocol (matches DeepMethyGene variant B): geneEXPLORE's patient-grouped 10 folds (set.seed(1234),
# same code as the geneEXPLORE script) -> folds 1-7 train, 8 val, 9-10 test (174 samples).
# X = methylation M-values of all 450K probes within +-10 Mb of the gene's promoter, built from
# geneEXPLORER/BRCA.data.Rdata with the authors' findOverlaps code; y = data$gene.exp row.
#   enet_valselect: glmnet(alpha=0.5) lambda path fit on train; lambda = argmin val MSE; score test once.
#   enet_cv18:      cv.glmnet(alpha=0.5) on train+val with the existing patient-grouped fold ids 1-8,
#                   lambda.min, score test once (closest to the authors' protocol).
# Score = squared Pearson r on test (0 if predictions are constant, as in geneEXPLORE).
# Also checks that X / y / probe counts equal what DMG was trained on (DeepMethyGene/data).
#
# Usage (from repo root):
#   R_LIBS_USER=~/Library/R/library Rscript fair_compare/enet_fixed_split.R [n_cores=4]
# Writes fair_compare/out/enet_r2.tsv, enet_preds.tsv, enet_checks.tsv, enet_timing.txt

suppressMessages({library(GenomicRanges); library(glmnet); library(parallel)})
args <- commandArgs(trailingOnly=TRUE)
n.cores <- if (length(args) >= 1) as.integer(args[1]) else 4L
ge.dir <- "geneEXPLORER"; dmg.dir <- "DeepMethyGene"; out.dir <- "fair_compare/out"
dir.create(out.dir, showWarnings=FALSE, recursive=TRUE)

genes <- unique(read.delim(file.path(dmg.dir, "cloud_results/dmg_bf16.tsv"))$gene)
cat(length(genes), "genes\n")
t.load <- Sys.time()
load(file.path(ge.dir, "BRCA.data.Rdata"))
cat("loaded BRCA.data.Rdata in", round(difftime(Sys.time(), t.load, units="secs")), "s\n")
sample.id <- colnames(data$meth); patient.id <- substr(sample.id, 1, 12)

# ---- authors' patient-grouped fold ids ----
nfolds <- 10
dup.tf <- duplicated(patient.id) | duplicated(patient.id, fromLast=TRUE)
dup.unique.id <- unique(patient.id[dup.tf])
set.seed(1234)
sam1 <- sample(rep(seq(nfolds), length=length(dup.unique.id)))
dup.unique.foldid <- data.frame(patient.id=dup.unique.id, foldid=sam1)
sam2 <- sample(rep(nfolds:1, length=sum(!dup.tf)))
rest.foldid <- data.frame(patient.id=patient.id[!dup.tf], foldid=sam2)
mergy.foldid <- rbind(dup.unique.foldid, rest.foldid)
foldid <- mergy.foldid[match(patient.id, mergy.foldid$patient.id), "foldid"]
smp <- read.csv(file.path(dmg.dir, "data/samples.csv"))
stopifnot(identical(smp$sample.id, sample.id), identical(as.integer(smp$foldid), as.integer(foldid)))
tr <- which(foldid <= 7); va <- which(foldid == 8); te <- which(foldid >= 9); tv <- which(foldid <= 8)
cat("split sizes: train", length(tr), "val", length(va), "test", length(te), "\n")

# ---- DMG inputs, for the equality checks ----
dmg.genes <- read.csv(file.path(dmg.dir, "data/genes.csv"))
dmg.expr <- read.csv(file.path(dmg.dir, "data/expr.csv"), check.names=FALSE)
stopifnot(identical(dmg.expr$sample.id, sample.id))

promoter <- read.delim(file.path(ge.dir, "hg19_promoter.txt"))
promoter.range <- GRanges(seqnames=promoter$chrID, ranges=IRanges(start=promoter$start, end=promoter$end),
                          strand=promoter$strand, gene.name=promoter$gene.name)
enhancer.range <- 1e7
r2 <- function(p, y) if (var(p) == 0 || var(y) == 0) 0 else cor(p, y)^2

t.all <- Sys.time()
res <- mclapply(genes, function(g) {
  promoter.range1 <- promoter.range[promoter.range$gene.name == g]
  candi <- GRanges(seqnames=seqnames(promoter.range1),
                   IRanges(start=start(ranges(promoter.range1)) - enhancer.range,
                           end=end(ranges(promoter.range1)) + enhancer.range))
  probe.id <- unique(queryHits(findOverlaps(data$meth.range, candi)))
  y <- t(data$gene.exp[rownames(data$gene.exp) == g, , drop=FALSE])
  x <- t(data$meth[probe.id, ]); x <- apply(x, 2, as.double)
  n.rows <- ncol(y); y <- as.numeric(y[, 1])
  # checks vs DMG inputs: probe count, y, and x (float32 export, so compare column means)
  chk <- data.frame(gene=g, n_promoters=length(promoter.range1), n_expr_rows=n.rows, n_probes=ncol(x),
                    n_probes_dmg=dmg.genes$n_probes[dmg.genes$gene == g],
                    y_maxabsdiff=max(abs(y - dmg.expr[[g]])))
  colmeans <- colMeans(x)

  # enet_valselect
  t0 <- Sys.time()
  fit <- glmnet(x[tr, ], y[tr], alpha=0.5)
  pv <- predict(fit, x[va, ])
  mse <- colMeans((pv - y[va])^2)
  best <- which.min(mse)
  p1 <- as.numeric(predict(fit, x[te, , drop=FALSE], s=fit$lambda[best]))
  s1 <- as.numeric(difftime(Sys.time(), t0, units="secs"))
  # enet_cv18
  t0 <- Sys.time()
  cvf <- cv.glmnet(x[tv, ], y[tv], alpha=0.5, foldid=foldid[tv])
  p2 <- as.numeric(predict(cvf, x[te, , drop=FALSE], s="lambda.min"))
  s2 <- as.numeric(difftime(Sys.time(), t0, units="secs"))

  list(chk=chk, colmeans=colmeans,
       r2=data.frame(gene=g, n_probes=ncol(x), enet_valselect=r2(p1, y[te]), enet_cv18=r2(p2, y[te]),
                     valselect_lambda_idx=best, valselect_nlambda=length(fit$lambda),
                     valselect_nonzero=fit$df[best],
                     cv18_nonzero=cvf$nzero[cvf$index["min", 1]],
                     secs_valselect=s1, secs_cv18=s2),
       preds=rbind(data.frame(gene=g, model="enet_valselect", sample.id=sample.id[te], y=y[te], pred=p1),
                   data.frame(gene=g, model="enet_cv18", sample.id=sample.id[te], y=y[te], pred=p2)))
}, mc.cores=n.cores, mc.preschedule=FALSE)
wall <- as.numeric(difftime(Sys.time(), t.all, units="secs"))
bad <- !sapply(res, is.list)
if (any(bad)) stop("failed genes: ", paste(genes[bad], collapse=", "), "\n", paste(res[bad], collapse="\n"))

r2tab <- do.call(rbind, lapply(res, `[[`, "r2"))
chk <- do.call(rbind, lapply(res, `[[`, "chk"))
write.table(r2tab, file.path(out.dir, "enet_r2.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
write.table(do.call(rbind, lapply(res, `[[`, "preds")), file.path(out.dir, "enet_preds.tsv"),
            sep="\t", quote=FALSE, row.names=FALSE)
# column means of X per gene, concatenated in DMG probe order, for the python-side X check
con <- file(file.path(out.dir, "enet_x_colmeans.f64"), "wb"); writeBin(unlist(lapply(res, `[[`, "colmeans")), con); close(con)
write.table(chk, file.path(out.dir, "enet_checks.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
writeLines(c(sprintf("wall_seconds_100genes_%dcores\t%.1f", n.cores, wall),
             sprintf("sum_secs_valselect\t%.1f", sum(r2tab$secs_valselect)),
             sprintf("sum_secs_cv18\t%.1f", sum(r2tab$secs_cv18))), file.path(out.dir, "enet_timing.txt"))
cat("checks: probe counts match", all(chk$n_probes == chk$n_probes_dmg),
    "| max |y - DMG y|", max(chk$y_maxabsdiff), "| multi-row genes", sum(chk$n_expr_rows > 1),
    "| multi-promoter genes", sum(chk$n_promoters > 1), "\n")
cat(sprintf("wall %.0f s on %d cores; mean R2 valselect %.3f, cv18 %.3f\n", wall, n.cores,
            mean(r2tab$enet_valselect), mean(r2tab$enet_cv18)))
