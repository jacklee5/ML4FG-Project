# 01/23/21
# install GenomicRanges, glmnet, data.table, R.utils, and REMP
# input study abbreviation
# default range is +-10Mb from promoter regions (enhancer.range)

library(GenomicRanges)
library(glmnet)
#source("divide.data.r")
study <- "BRCA"

# ---- local run settings (added for running outside the authors' server) ----
n.cores     <- as.integer(Sys.getenv("GENEEXPLORE_CORES", "4"))   # authors used 50; keep low on a 16 GB laptop
max.genes   <- as.integer(Sys.getenv("GENEEXPLORE_MAX_GENES", "0")) # 0 = all genes; e.g. 20 for a smoke test
max.retries <- 3                                                    # stop retrying genes that keep failing
# Fold strategy: "random" = authors' patient-grouped random 10-fold CV (default);
# "purity" = scored primary tumors only, folds = 10 contiguous bins of CPE tumor purity;
# "tumor"  = same scored primary tumors as "purity", but the authors' random folds (control that
#            separates the effect of dropping normals from the effect of purity-binned folds)
split.strategy <- Sys.getenv("GENEEXPLORE_SPLIT", "random")
stopifnot(split.strategy %in% c("random", "purity", "tumor"))
run.tag <- if (split.strategy == "random") "" else paste0(".", split.strategy)        # keeps outputs from overwriting each other
# Genes are trained and saved in chunks so memory stays bounded and an interrupted run resumes
# from the last saved chunk (all 13,982 full cv.glmnet objects need ~16 GB if held at once).
chunk.size  <- as.integer(Sys.getenv("GENEEXPLORE_CHUNK", "500"))
# 1 = also save the full cv.glmnet object per gene (~1.1 MB each) to separate per-chunk files
keep.full   <- Sys.getenv("GENEEXPLORE_KEEP_FULL", "0") == "1"
options(mc.cores = n.cores)
# ---------------------------------------------------------------------------

file <- paste("https://tcga.xenahubs.net/download/TCGA.",study,".sampleMap/HumanMethylation450.gz",sep="")
options(timeout = 3600)
library(R.utils)
if (!file.exists(paste("HumanMethylation450_",study, sep=""))) {
  download.file(file, paste("HumanMethylation450_",study,".gz", sep=""), mode="wb")
  gunzip(paste("HumanMethylation450_",study,".gz", sep=""))
}
file2 <- paste("https://tcga.xenahubs.net/download/TCGA.",study,".sampleMap/HiSeqV2.gz",sep="")

if (!file.exists(paste("HiSeqV2_",study, sep=""))) {
  download.file(file2, paste("HiSeqV2_",study,".gz", sep=""), mode="wb")
  gunzip(paste("HiSeqV2_",study,".gz", sep=""))
}

source("read.data.preprocessing_function_infinite.r")
if (!file.exists(paste(study,".data.Rdata", sep=""))) data.processing(study)  # skip if already preprocessed

load(paste(study,".data.Rdata", sep=""))
load(paste("probe.per.promoter_",study,".Rdata", sep=""))
sample.id<-colnames(data$meth)
patient.id <- substr(sample.id, 1, 12)

if (split.strategy != "random") {
  # CPE consensus purity (Aran et al. 2015, via TCGAbiolinks::Tumor.purity)
  purity.tab <- read.csv(paste("purity_CPE_", study, ".csv", sep=""), stringsAsFactors=FALSE)
  purity <- purity.tab$CPE[match(sample.id, substr(purity.tab$Sample.ID, 1, 15))]
  keep <- substr(sample.id, 14, 15) == "01" & !is.na(purity)    # drop normals, metastases, unscored tumors
  cat(split.strategy, "split: keeping", sum(keep), "of", length(keep), "samples\n")
  data$meth <- data$meth[, keep]
  data$gene.exp <- data$gene.exp[, keep, drop=FALSE]
  sample.id <- sample.id[keep]; patient.id <- patient.id[keep]; purity <- purity[keep]
  stopifnot(!any(duplicated(patient.id)))                       # one tumor per patient, so bins can't split a patient
  purity.foldid <- ceiling(rank(purity, ties.method="first") * 10 / length(purity))  # 1 = lowest purity
  purity.bin.range <- do.call(rbind, tapply(purity, purity.foldid, range))         # rows = bins, cols = min/max
  colnames(purity.bin.range) <- c("min", "max")
  print(purity.bin.range)
}

# Per-bin R^2 (purity and tumor modes; in tumor mode the bins are only used for scoring): squared correlation of out-of-fold predictions with observed
# expression *within* each purity bin, so between-bin (purity-driven) variation does not count.
# 0 when predictions are constant within a bin, matching the pooled-R^2 convention below.
fold.r2 <- function(pred, y, foldid) {
  sapply(sort(unique(foldid)), function(f) {
    i <- foldid == f
    if (var(pred[i]) == 0 || var(y[i]) == 0) 0 else cor(pred[i], y[i])^2
  })
}

dup.tf <- duplicated(patient.id)|duplicated(patient.id, fromLast=TRUE)
dup.id <- patient.id[dup.tf]
dup.unique.id <- unique(dup.id)
#test<-foldids[patient.id%in%dup.unique.id ,]
#test[order(test$patient.id),]


promoter<-read.delim("hg19_promoter.txt")
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end), strand = promoter$strand, gene.name =promoter$gene.name)

gene.lists <-promoter.range$gene.name[promoter.range$gene.name %in% rownames(data$gene.exp)]

gene.list2 <- gene.lists[gene.lists %in% names(probe.per.promoter)]

n <- sum(ncol(data$gene.exp))
curi<-1
nfolds<-10
lambda.rule <- "lambda.min"
#save(gene.list2, file="genome.list.Rdata")
#save(gene.list2, file="gene.list2.Rdata")
#gene.list2 <-gene.list2[1:20]
if (max.genes > 0) gene.list2 <- gene.list2[seq_len(min(max.genes, length(gene.list2)))]
enhancer.range=1e7
library(parallel)
fn.cv.R2 <- function(seq.num, k) {

  sub.gene.list <- gene.list2[seq.num]
  cv.R2.all.probe.result <- mclapply(1:length(seq.num),function(curi) {
    
     
    print(paste(curi,"th running",sep=""))
    promoter.range1 <- promoter.range[promoter.range$gene.name == sub.gene.list[curi]]
    
    candi.enhancer.range1<- GRanges(seqnames=seqnames(promoter.range1), IRanges(start=start(ranges(promoter.range1)) -enhancer.range,end=end(ranges(promoter.range1)) + enhancer.range),gene.name=promoter.range1$gene.name)
    probe.id <- unique(queryHits(findOverlaps(data$meth.range, candi.enhancer.range1)))
    #probe.name.unique <- unique(c(promoter.probe.name, gene.body.probe.name))
    y=t(data$gene.exp[rownames(data$gene.exp) ==  sub.gene.list[curi],,drop=FALSE])
    x=t(data$meth[ probe.id,])
    
    
    
    p<-ncol(data)-1
    # x1 = data[,-ncol(data)]
    set.seed(1234)
    sam1<- sample(rep(seq(nfolds), length = length(dup.unique.id)))
    
    dup.unique.foldid<- data.frame(patient.id=dup.unique.id, foldid=sam1)
    sam2<- sample(rep(nfolds:1, length = sum(!dup.tf)))
    
    rest.foldid<- data.frame(patient.id=patient.id[!dup.tf], foldid=sam2)
    
    mergy.foldid <- rbind(dup.unique.foldid, rest.foldid)
    
    #foldids <- data.frame(sample.id=sample.id, mergy.foldid[match(patient.id, mergy.foldid$patient.id),])
    foldid <- mergy.foldid[match(patient.id, mergy.foldid$patient.id),"foldid"]
    if (split.strategy == "purity") foldid <- purity.foldid
    
    
    x=apply(x,2,as.double)
    ny <- ncol(y)
    if(ny ==1) {
      y <- as.numeric(y)
      cv.fit <- cv.glmnet(x, y, keep=TRUE, alpha=0.5, foldid=foldid)
      #coef(cv.fit, s=lambda.rule)
      id<-which(cv.fit$lambda == cv.fit$lambda.min)
      if(var(cv.fit$fit.preval[,id])!=0) {
        R2 <- cor(cv.fit$fit.preval[,id],y)^2
      } else {
        R2 <- 0
      }
      fR2 <- if (split.strategy != "random") fold.r2(cv.fit$fit.preval[,id], y, purity.foldid) else NULL
      best.fit <- cv.fit
    } else {

      sR2 <- rep(0, ny)
      fR2.rows <- vector("list", ny)
      for(i in 1:ny) {
        y.m <- as.numeric(y[,i])
        cv.fit <- cv.glmnet(x, y.m, keep=TRUE, alpha=0.5, foldid=foldid)
        id<-which(cv.fit$lambda == cv.fit$lambda.min)
        
        if(var(cv.fit$fit.preval[,id])!=0) {
          sR2[i] <- cor(cv.fit$fit.preval[,id],y.m)^2
        } else {
          sR2[i] <- 0
        }
        if (split.strategy != "random") fR2.rows[[i]] <- fold.r2(cv.fit$fit.preval[,id], y.m, purity.foldid)
        if (i == 1 || sR2[i] > max(sR2[seq_len(i-1)])) best.fit <- cv.fit  # model of the reported row

      }
      R2 <- max(sR2)
      fR2 <- fR2.rows[[which.max(sR2)]]   # per-fold R^2 of the same row whose pooled R^2 is reported
    }
    # Compact model: selected CpGs and weights at lambda.min (intercept included)
    cf <- coef(best.fit, s="lambda.min")
    nz <- which(cf[,1] != 0)
    model <- list(lambda.min=best.fit$lambda.min, coef=setNames(cf[nz,1], rownames(cf)[nz]), n.probes=ncol(x))
    list(R2=unname(R2), fold.R2=fR2, model=model, cv.fit=if (keep.full) best.fit else NULL)
    }, mc.cores=n.cores)
}

# ---- chunked training with checkpoints ----
out.prefix <- paste("cv.R2.",study,".",c(enhancer.range/1000000),"M.expression.enet.0.5.m.meth",run.tag,
                    if (max.genes > 0) paste0(".first", max.genes) else "", sep="")  # subset runs never overwrite full runs
chunk.dir <- paste(out.prefix, ".chunks", sep="")
dir.create(chunk.dir, showWarnings=FALSE)
chunks <- split(seq_along(gene.list2), ceiling(seq_along(gene.list2) / chunk.size))
cat("training", length(gene.list2), "genes in", length(chunks), "chunks of up to", chunk.size, "->", chunk.dir, "\n")

for (ci in seq_along(chunks)) {
  idx <- chunks[[ci]]
  chunk.genes <- gene.list2[idx]
  chunk.file <- file.path(chunk.dir, sprintf("chunk_%04d.Rdata", ci))
  if (file.exists(chunk.file)) {                       # resume: skip chunks already saved
    prev <- new.env(); load(chunk.file, envir=prev)
    if (!identical(prev$chunk.genes, chunk.genes))
      stop(chunk.file, " holds different genes (chunk size or gene list changed); delete ", chunk.dir, " to start over")
    n.prev.failed <- sum(is.na(prev$chunk.R2))
    if (n.prev.failed == 0) {
      cat(sprintf("chunk %d/%d already saved, skipping\n", ci, length(chunks)))
      next
    }
    # a chunk saved with failed genes is refit, so fixing the cause and rerunning recovers them
    cat(sprintf("chunk %d/%d was saved with %d failed genes, refitting\n", ci, length(chunks), n.prev.failed))
  }
  res <- vector("list", length(idx))
  todo <- seq_along(idx)
  for (k in seq_len(max.retries)) {                    # retry genes whose worker errored
    if (length(todo) == 0) break
    out <- fn.cv.R2(idx[todo])
    good <- !sapply(out, function(r) is.null(r) || inherits(r, "try-error"))
    res[todo[good]] <- out[good]
    todo <- todo[!good]
  }
  chunk.R2 <- setNames(sapply(res, function(r) if (is.null(r)) NA_real_ else r$R2), chunk.genes)
  chunk.models <- setNames(lapply(res, function(r) r$model), chunk.genes)
  chunk.fold.R2 <- if (split.strategy != "random")
    do.call(rbind, lapply(res, function(r) if (is.null(r)) rep(NA_real_, nfolds) else r$fold.R2)) else NULL
  tmp <- paste(chunk.file, ".tmp", sep="")             # write then rename, so a crash never leaves a half-written chunk
  save(chunk.genes, chunk.R2, chunk.models, chunk.fold.R2, file=tmp)
  if (keep.full) {
    chunk.full <- setNames(lapply(res, function(r) r$cv.fit), chunk.genes)
    save(chunk.genes, chunk.full, file=file.path(chunk.dir, sprintf("full_%04d.Rdata", ci)))
    rm(chunk.full)
  }
  file.rename(tmp, chunk.file)
  cat(sprintf("chunk %d/%d saved: %d genes, %d failed, %s\n", ci, length(chunks), length(idx), length(todo), format(Sys.time())))
  rm(res, out); invisible(gc())
}

# ---- combine chunks into the final results file ----
all.cv.R2 <- c(); train.models <- list(); fold.list <- list()
for (ci in seq_along(chunks)) {
  e <- new.env(); load(file.path(chunk.dir, sprintf("chunk_%04d.Rdata", ci)), envir=e)
  all.cv.R2 <- c(all.cv.R2, e$chunk.R2)
  train.models <- c(train.models, e$chunk.models)
  if (split.strategy != "random") fold.list[[ci]] <- e$chunk.fold.R2
}
ok <- !is.na(all.cv.R2)
all.cv.R2 <- all.cv.R2[ok]
train.models <- train.models[ok]   # per gene: lambda.min, coef (nonzero CpG weights + intercept), n.probes
n <- ncol(data$meth)
saved.objects <- c('all.cv.R2', 'train.models')
if (split.strategy != "random") {
  all.fold.R2 <- do.call(rbind, fold.list)[ok, , drop=FALSE]
  dimnames(all.fold.R2) <- list(names(all.cv.R2), paste0("bin", 1:nfolds))  # bin1 = lowest purity
  saved.objects <- c(saved.objects, 'all.fold.R2', 'purity.bin.range')
}
cat("finished:", sum(ok), "genes,", sum(!ok), "failed\n")
save(list=saved.objects, file=paste(out.prefix, ".train.models.Rdata", sep=""))

#fit <- train.models[[which(names(train.models) == "CHMP1B")]]

#coef(fit$cv.fit)