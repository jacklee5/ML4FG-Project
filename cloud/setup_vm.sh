#!/usr/bin/env bash
# Runs ON the VM (Ubuntu 24.04): installs current R from CRAN (same major version as the Mac, 4.6)
# and geneEXPLORER's packages with the current Bioconductor. Ubuntu's own r-base is older, and its
# Bioconductor cannot read GRanges objects saved by the current one (missing package 'Seqinfo').
set -euo pipefail

# CRAN's Ubuntu repository (https://cran.r-project.org/bin/linux/ubuntu/)
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends software-properties-common dirmngr wget
wget -qO- https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc | sudo tee /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc > /dev/null
sudo add-apt-repository -y "deb https://cloud.r-project.org/bin/linux/ubuntu $(lsb_release -cs)-cran40/"
sudo apt-get update -y
sudo apt-get install -y r-base r-base-dev build-essential libcurl4-openssl-dev libssl-dev \
  libxml2-dev libfontconfig1-dev libharfbuzz-dev libfribidi-dev libpng-dev libjpeg-dev libtiff5-dev zlib1g-dev
R --version | head -1

# Fresh package library: packages built for the old R would not load in the new one
rm -rf ~/R/library && mkdir -p ~/R/library
echo 'R_LIBS_USER=~/R/library' > ~/.Renviron
Rscript -e '
options(repos = c(CRAN = "https://packagemanager.posit.co/cran/__linux__/noble/latest"),
        HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version$platform, R.version$arch, R.version$os)),
        Ncpus = parallel::detectCores())
install.packages(c("glmnet", "data.table", "R.utils", "BiocManager"))
BiocManager::install(c("GenomicRanges", "REMP", "IlluminaHumanMethylation450kanno.ilmn12.hg19"), ask = FALSE, update = FALSE)
pk <- c("glmnet","data.table","R.utils","GenomicRanges","REMP","IlluminaHumanMethylation450kanno.ilmn12.hg19")
ok <- sapply(pk, requireNamespace, quietly = TRUE); print(ok); if (!all(ok)) quit(status = 1)
cat("R", as.character(getRversion()), "| Bioconductor", as.character(BiocManager::version()),
    "| REMP", as.character(packageVersion("REMP")), "\n")'

# If the data is already uploaded, prove the Mac-saved GRanges objects work here
if [ -f ~/geneEXPLORER/BRCA.data.Rdata ]; then
  cd ~/geneEXPLORER && Rscript -e '
suppressMessages(library(GenomicRanges)); load("BRCA.data.Rdata")
win <- GRanges("chr10", IRanges(1, 2e7))
cat("data check: ", ncol(data$meth), "samples,", length(unique(queryHits(findOverlaps(data$meth.range, win)))), "probes in a test window\n")'
fi
echo "setup done"
