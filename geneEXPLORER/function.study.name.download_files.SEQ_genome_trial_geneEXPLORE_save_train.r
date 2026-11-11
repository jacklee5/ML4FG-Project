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
# "purity" = scored primary tumors only, folds = 10 contiguous bins of CPE tumor purity
split.strategy <- Sys.getenv("GENEEXPLORE_SPLIT", "random")
stopifnot(split.strategy %in% c("random", "purity"))
run.tag <- if (split.strategy == "purity") ".purity" else ""        # keeps outputs from overwriting each other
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

if (split.strategy == "purity") {
  # CPE consensus purity (Aran et al. 2015, via TCGAbiolinks::Tumor.purity)
  purity.tab <- read.csv(paste("purity_CPE_", study, ".csv", sep=""), stringsAsFactors=FALSE)
  purity <- purity.tab$CPE[match(sample.id, substr(purity.tab$Sample.ID, 1, 15))]
  keep <- substr(sample.id, 14, 15) == "01" & !is.na(purity)    # drop normals, metastases, unscored tumors
  cat("purity split: keeping", sum(keep), "of", length(keep), "samples\n")
  data$meth <- data$meth[, keep]
  data$gene.exp <- data$gene.exp[, keep, drop=FALSE]
  sample.id <- sample.id[keep]; patient.id <- patient.id[keep]; purity <- purity[keep]
  stopifnot(!any(duplicated(patient.id)))                       # one tumor per patient, so bins can't split a patient
  purity.foldid <- ceiling(rank(purity, ties.method="first") * 10 / length(purity))  # 1 = lowest purity
  purity.bin.range <- do.call(rbind, tapply(purity, purity.foldid, range))         # rows = bins, cols = min/max
  colnames(purity.bin.range) <- c("min", "max")
  print(purity.bin.range)
}

# Per-fold R^2 (purity mode): squared correlation of out-of-fold predictions with observed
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
      fR2 <- if (split.strategy == "purity") fold.r2(cv.fit$fit.preval[,id], y, foldid) else NULL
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
        if (split.strategy == "purity") fR2.rows[[i]] <- fold.r2(cv.fit$fit.preval[,id], y.m, foldid)

      }
      R2 <- max(sR2)
      fR2 <- fR2.rows[[which.max(sR2)]]   # per-fold R^2 of the same row whose pooled R^2 is reported
    }
    names(R2) <- sub.gene.list[curi]
    list(cv.fit=cv.fit, R2=R2, fold.R2=fR2)
    }, mc.cores=n.cores)
  #save(test.R2, file=paste("test.R2.GSE39004.m.meth.ngene=",length(test.R2),".testR2.Rdata",sep=""))
  save(cv.R2.all.probe.result, file=paste("cv.R2.",study,".",c(enhancer.range/1000000),"M.expression.enet.0.5.m.meth",run.tag,".",k,"th.running.Rdata",sep=""))
}

all.cv.R2 <- rep(NA,length(gene.list2))
names(all.cv.R2) <- gene.list2
train.models <- vector("list", length=length(gene.list2))
names(train.models) <- gene.list2
if (split.strategy == "purity") {
  all.fold.R2 <- matrix(NA_real_, nrow=length(gene.list2), ncol=nfolds,
                        dimnames=list(gene.list2, paste0("bin", 1:nfolds)))  # bin1 = lowest purity
}
seq.num <- 1: length(gene.list2)

k<-1
while(length(seq.num) !=0 && k <= max.retries) {
  print(paste(k,"th.running",sep=""))
  
  fn.cv.R2(seq.num, k)
  
  load(paste("cv.R2.",study,".",c(enhancer.range/1000000),"M.expression.enet.0.5.m.meth",run.tag,".",k,"th.running.Rdata",sep=""))
  R2 <- unlist(lapply(cv.R2.all.probe.result, function(x) x$R2))
  cv.fits <-lapply(cv.R2.all.probe.result, function(x) x[1])
   
  all.cv.R2[match(names(R2), names(all.cv.R2))] <- R2
  train.models[match(names(R2), names(all.cv.R2))] <- cv.fits
  if (split.strategy == "purity") {
    ok <- !sapply(cv.R2.all.probe.result, function(x) is.null(x$fold.R2))
    all.fold.R2[names(R2), ] <- do.call(rbind, lapply(cv.R2.all.probe.result[ok], function(x) x$fold.R2))
  }
  k <- k+1
  seq.num <- which(is.na(all.cv.R2))
  
}

all.cv.R2 <- all.cv.R2[!is.na(all.cv.R2)]
#pred.gene.exp <- pred.gene.exp[!is.na(all.cv.R2), ]
n <- ncol(data$meth)
saved.objects <- c('all.cv.R2', 'train.models')
if (split.strategy == "purity") {
  all.fold.R2 <- all.fold.R2[names(all.cv.R2), , drop=FALSE]
  saved.objects <- c(saved.objects, 'all.fold.R2', 'purity.bin.range')
}
save(list=saved.objects, file=paste("cv.R2.",study,".",c(enhancer.range/1000000),"M.expression.enet.0.5.m.meth",run.tag,".train.models.Rdata",sep="")) 

#fit <- train.models[[which(names(train.models) == "CHMP1B")]]

#coef(fit$cv.fit)