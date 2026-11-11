# 12/11/19
library(data.table)
library(REMP)
#study <- "GBMLGG"
data.processing <- function(study){

# ---- memory-lean rewrite (same computation as the original; fits in 16 GB) ----
# Original kept data.frame + beta + M + apply() temporaries (>16 GB for BRCA).
# Here: fread -> convert each column beta->M in place -> fill one preallocated matrix.
dt <- fread(paste("HumanMethylation450_",study, sep=""), header=TRUE, check.names=FALSE)
probe.ids <- dt[[1]]; dt[, 1 := NULL]
meth.m <- matrix(NA_real_, nrow=nrow(dt), ncol=ncol(dt), dimnames=list(probe.ids, copy(names(dt))))  # copy(): data.table's := edits names in place
for (j in rev(seq_len(ncol(dt)))) {          # fill from the end and drop each column as we go
  b <- dt[[j]]
  m <- log2(b/(1-b))
  m[!is.na(b) & b == 1] <- 10                # remove infinite case (as original)
  m[!is.na(b) & b == 0] <- -10
  meth.m[, j] <- m
  dt[, (j) := NULL]
}
rm(dt, b, m); invisible(gc())

n <- ncol(meth.m)
percent.na <- rowSums(is.na(meth.m))/n
impute.ind <- percent.na!=0&percent.na<=0.2
if(sum(impute.ind) <= 30000) impute.ind <- percent.na<=0.2   # original's else-branch
temp <- grooMethy(meth.m[impute.ind,])
meth.m[impute.ind,] <- getM(temp)            # impute in place instead of copying
rm(temp); invisible(gc())

any.na <- rowSums(is.na(meth.m)) > 0
print(sum(any.na)/nrow(meth.m))              # fraction of probes dropped
meth.m <- meth.m[!any.na,]                   # no missing value only
invisible(gc())

##################################################
# gene expression
gene.exp0<- read.table(paste("HiSeqV2_",study, sep=""),header=TRUE, row.names=1,check.names=FALSE)

gene.exp.mean <- rowMeans(gene.exp0)
high.gene.exp <- gene.exp0[gene.exp.mean>1,]
meth0 <- meth.m[, colnames(meth.m) %in% colnames(high.gene.exp)]
rm(meth.m); invisible(gc())
gene.exp <- high.gene.exp[,colnames(meth0)]
print(dim(gene.exp))
# ---- end rewrite ----
dim(gene.exp) #17225   542
library(IlluminaHumanMethylation450kanno.ilmn12.hg19)
probe <- getAnnotation(IlluminaHumanMethylation450kanno.ilmn12.hg19, 
                       what = "Locations")
probe.range <- GRanges(seqnames = probe$chr, ranges = IRanges(probe$pos, 
                                                              width = 1, names = rownames(probe)), strand = probe$strand, 
                       name = rownames(probe))

id <- match(rownames(meth0), names(probe.range))
sort.non.na.id <- sort(id[!is.na(id)])
meth.range <- probe.range[sort.non.na.id]

meth<- meth0[names(meth.range),]

data <- list(meth=meth, gene.exp=gene.exp, meth.range=meth.range)
rm(meth0, meth); invisible(gc())
#save(data, file="data.Rdata" )

#synonym search

promoter<-read.delim("hg19_promoter.txt")
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end), strand = promoter$strand, gene.name =promoter$gene.name)


source("synonym.search.r")
syn.name<- synonym.search(promoter.range$gene.name,rownames(data$gene.exp))

org.name<-rownames(data$gene.exp)


data$gene.exp<- as.matrix(data$gene.exp)
rownames(data$gene.exp) <- syn.name
save(data,file=paste(study,".data.Rdata", sep=""))
######################################
# promoter.per.probe
promoter<-read.delim("hg19_promoter.txt")
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end), strand = promoter$strand, gene.name =promoter$gene.name)

#load("HNSC.data2.Rdata")

probe.range <- data$meth.range
ids <- unique(subjectHits(findOverlaps(probe.range, promoter.range)))
sids <- sort(ids)
library(parallel)
probe.per.promoter<-mclapply(1:length(sids), function(curi){
  num<-sids[curi]
  probe.range[queryHits(findOverlaps(probe.range, 
                                     promoter.range[num]))]
},mc.cores=getOption("mc.cores", 4))
names(probe.per.promoter) <- promoter$gene.name[sids]
save(probe.per.promoter, file=paste("probe.per.promoter_",study,".Rdata", sep=""))
}
