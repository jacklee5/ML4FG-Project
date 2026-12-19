# COPY of enet_fixed_split_all.R that ALSO saves validation predictions (enet_all_valpreds.tsv),
# needed to choose ensemble weights without touching test. Identical fits otherwise.
# geneEXPLORE (elastic net) refit on the fixed split, for ALL genes (extends enet_fixed_split.R,
# which did the 100 DeepMethyGene genes). Self-contained: needs only geneEXPLORER's
# BRCA.data.Rdata, probe.per.promoter_BRCA.Rdata and hg19_promoter.txt, so it runs on the VM.
#
# Protocol (same as enet_valselect in enet_fixed_split.R, DeepMethyGene variant B convention):
#   geneEXPLORE's patient-grouped 10 folds (set.seed(1234), authors' code) -> folds 1-7 train,
#   8 val, 9-10 test (174 samples). X = M-values of all probes within +-10 Mb of the gene's
#   promoter(s) (authors' findOverlaps code; several promoters = union of windows, as in the
#   authors' script). glmnet(alpha=0.5) lambda path fit on train, lambda = argmin val MSE,
#   test scored once. Score = squared Pearson r (0 if predictions constant), also coef. of det.
#   Genes with several expression rows: every row is fitted; the reported row is the one with the
#   lowest VAL MSE at its selected lambda (geneEXPLORE's best-row rule, without looking at test).
#   ENET_CV18=1 additionally fits cv.glmnet on train+val with fold ids 1-8 (lambda.min); ~8x slower.
#
# Checkpointed in chunks (Spot-safe): rerunning skips finished chunks.
# Usage (from the directory holding the geneEXPLORER data files, or set ENET_DATA_DIR):
#   Rscript enet_fixed_split_all.R [n_cores=4] [max_genes=0 (all)]
# Writes $ENET_OUT_DIR (default ./enet_all_out): chunks/chunk_NNNN.Rdata, then
#   enet_all_r2.tsv (one row per gene), enet_all_rows.tsv (every expression row),
#   enet_all_preds.tsv (test predictions of the reported row), enet_all_timing.txt

suppressMessages({library(GenomicRanges); library(glmnet); library(parallel)})
args <- commandArgs(trailingOnly=TRUE)
n.cores <- if (length(args) >= 1) as.integer(args[1]) else 4L
max.genes <- if (length(args) >= 2) as.integer(args[2]) else 0L
data.dir <- Sys.getenv("ENET_DATA_DIR", ".")
out.dir <- Sys.getenv("ENET_OUT_DIR", "enet_val_out")
chunk.size <- as.integer(Sys.getenv("ENET_CHUNK", "500"))
do.cv18 <- Sys.getenv("ENET_CV18", "0") == "1"
chunk.dir <- file.path(out.dir, "chunks")
dir.create(chunk.dir, showWarnings=FALSE, recursive=TRUE)
study <- "BRCA"

t.start <- Sys.time()
load(file.path(data.dir, paste0(study, ".data.Rdata")))
load(file.path(data.dir, paste0("probe.per.promoter_", study, ".Rdata")))
sample.id <- colnames(data$meth); patient.id <- substr(sample.id, 1, 12)
stopifnot(identical(colnames(data$gene.exp), sample.id))

# ---- authors' patient-grouped fold ids ----
nfolds <- 10
dup.tf <- duplicated(patient.id) | duplicated(patient.id, fromLast=TRUE)
dup.unique.id <- unique(patient.id[dup.tf])
set.seed(1234)
sam1 <- sample(rep(seq(nfolds), length=length(dup.unique.id)))
sam2 <- sample(rep(nfolds:1, length=sum(!dup.tf)))
mergy.foldid <- rbind(data.frame(patient.id=dup.unique.id, foldid=sam1),
                      data.frame(patient.id=patient.id[!dup.tf], foldid=sam2))
foldid <- mergy.foldid[match(patient.id, mergy.foldid$patient.id), "foldid"]
tr <- which(foldid <= 7); va <- which(foldid == 8); te <- which(foldid >= 9); tv <- which(foldid <= 8)
stopifnot(!any(tapply(foldid, patient.id, function(f) length(unique(f)) > 1)))  # no patient straddles
cat("split sizes: train", length(tr), "val", length(va), "test", length(te), "\n")

# ---- authors' gene list ----
promoter <- read.delim(file.path(data.dir, "hg19_promoter.txt"))
promoter.range <- GRanges(seqnames=promoter$chrID, ranges=IRanges(start=promoter$start, end=promoter$end),
                          strand=promoter$strand, gene.name=promoter$gene.name)
gene.lists <- promoter.range$gene.name[promoter.range$gene.name %in% rownames(data$gene.exp)]
genes <- unique(gene.lists[gene.lists %in% names(probe.per.promoter)])
if (max.genes > 0) genes <- genes[seq_len(min(max.genes, length(genes)))]
cat(length(genes), "genes,", n.cores, "cores, cv18 =", do.cv18, "\n")
enhancer.range <- 1e7
r2 <- function(p, y) if (var(p) == 0 || var(y) == 0) 0 else cor(p, y)^2
cd <- function(p, y) 1 - sum((y - p)^2) / sum((y - mean(y))^2)

fit.gene <- function(g) {
  pr <- promoter.range[promoter.range$gene.name == g]
  candi <- GRanges(seqnames=seqnames(pr), IRanges(start=start(ranges(pr)) - enhancer.range,
                                                  end=end(ranges(pr)) + enhancer.range))
  probe.id <- unique(queryHits(findOverlaps(data$meth.range, candi)))
  Y <- t(data$gene.exp[rownames(data$gene.exp) == g, , drop=FALSE])
  x <- t(data$meth[probe.id, , drop=FALSE]); x <- apply(x, 2, as.double)
  rows <- lapply(seq_len(ncol(Y)), function(j) {
    y <- as.numeric(Y[, j])
    t0 <- Sys.time()
    fit <- glmnet(x[tr, ], y[tr], alpha=0.5)
    mse <- colMeans((predict(fit, x[va, ]) - y[va])^2)
    b <- which.min(mse)
    p <- as.numeric(predict(fit, x[te, , drop=FALSE], s=fit$lambda[b]))
    pv <- as.numeric(predict(fit, x[va, , drop=FALSE], s=fit$lambda[b]))
    out <- data.frame(gene=g, row=j, n_rows=ncol(Y), n_promoters=length(pr), n_probes=ncol(x),
                      val_mse=mse[b], enet_valselect=r2(p, y[te]), enet_valselect_cod=cd(p, y[te]),
                      lambda=fit$lambda[b], lambda_idx=b, nlambda=length(fit$lambda), nonzero=fit$df[b],
                      secs=as.numeric(difftime(Sys.time(), t0, units="secs")))
    if (do.cv18) {
      cvf <- cv.glmnet(x[tv, ], y[tv], alpha=0.5, foldid=foldid[tv])
      p2 <- as.numeric(predict(cvf, x[te, , drop=FALSE], s="lambda.min"))
      out$enet_cv18 <- r2(p2, y[te]); out$enet_cv18_cod <- cd(p2, y[te])
    }
    list(row=out, pred=p, vpred=pv)
  })
  tab <- do.call(rbind, lapply(rows, `[[`, "row"))
  best <- which.min(tab$val_mse)
  list(rows=tab, pred=rows[[best]]$pred, vpred=rows[[best]]$vpred)
}

chunks <- split(seq_along(genes), ceiling(seq_along(genes) / chunk.size))
for (ci in seq_along(chunks)) {
  f <- file.path(chunk.dir, sprintf("chunk_%04d.Rdata", ci))
  if (file.exists(f)) { cat("chunk", ci, "exists, skipping\n"); next }
  t0 <- Sys.time()
  cg <- genes[chunks[[ci]]]
  res <- mclapply(cg, function(g) tryCatch(fit.gene(g), error=function(e) conditionMessage(e)),
                  mc.cores=n.cores, mc.preschedule=FALSE)
  bad <- !sapply(res, is.list)
  if (any(bad)) cat("FAILED genes in chunk", ci, ":", paste(cg[bad], collapse=", "), "\n",
                    paste(unique(unlist(res[bad])), collapse="\n"), "\n")
  chunk.rows <- do.call(rbind, lapply(res[!bad], `[[`, "rows"))
  chunk.preds <- do.call(rbind, lapply(res[!bad], `[[`, "pred")); rownames(chunk.preds) <- cg[!bad]
  chunk.vpreds <- do.call(rbind, lapply(res[!bad], `[[`, "vpred")); rownames(chunk.vpreds) <- cg[!bad]
  chunk.failed <- cg[bad]
  save(chunk.rows, chunk.preds, chunk.vpreds, chunk.failed, file=paste0(f, ".tmp"))
  file.rename(paste0(f, ".tmp"), f)
  cat(sprintf("chunk %d/%d saved: %d genes, %d failed, %.0f s, %s\n", ci, length(chunks), length(cg),
              sum(bad), as.numeric(difftime(Sys.time(), t0, units="secs")), format(Sys.time())))
}

# ---- combine ----
all.rows <- list(); all.preds <- list(); all.vpreds <- list(); failed <- c()
for (ci in seq_along(chunks)) {
  e <- new.env(); load(file.path(chunk.dir, sprintf("chunk_%04d.Rdata", ci)), envir=e)
  all.rows[[ci]] <- e$chunk.rows; all.preds[[ci]] <- e$chunk.preds; all.vpreds[[ci]] <- e$chunk.vpreds; failed <- c(failed, e$chunk.failed)
}
rows <- do.call(rbind, all.rows)
preds <- do.call(rbind, all.preds); colnames(preds) <- sample.id[te]
vpreds <- do.call(rbind, all.vpreds); colnames(vpreds) <- sample.id[va]
best <- do.call(rbind, lapply(split(rows, rows$gene), function(d) d[which.min(d$val_mse), ]))
best <- best[match(intersect(genes, best$gene), best$gene), ]
write.table(rows, file.path(out.dir, "enet_all_rows.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
write.table(best, file.path(out.dir, "enet_all_r2.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
write.table(data.frame(gene=rownames(preds), preds, check.names=FALSE), file.path(out.dir, "enet_all_preds.tsv"),
            sep="\t", quote=FALSE, row.names=FALSE)
write.table(data.frame(gene=rownames(vpreds), vpreds, check.names=FALSE), file.path(out.dir, "enet_all_valpreds.tsv"),
            sep="\t", quote=FALSE, row.names=FALSE)
wall <- as.numeric(difftime(Sys.time(), t.start, units="secs"))
writeLines(c(sprintf("genes\t%d", nrow(best)), sprintf("failed\t%d", length(failed)),
             sprintf("cores\t%d", n.cores), sprintf("wall_seconds_this_session\t%.0f", wall),
             sprintf("sum_fit_secs\t%.0f", sum(rows$secs))), file.path(out.dir, "enet_all_timing.txt"))
cat(sprintf("finished: %d genes, %d failed; mean R2 valselect %.3f (median %.3f)\n", nrow(best),
            length(failed), mean(best$enet_valselect), median(best$enet_valselect)))
