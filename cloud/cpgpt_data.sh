#!/usr/bin/env bash
# VM-side data step for the CpGPT job (called by cpgpt_driver.sh): download the public TCGA-BRCA
# HumanMethylation450 matrix from UCSC Xena (same URL geneEXPLORE uses), check it against the laptop
# copy (md5 in ~/cpgpt/expected_md5.txt), and build ~/cpgpt/input/beta.npy with
# main_exp/cpgpt/prepare_input.py (same script as on the laptop). Fails unless the resulting
# beta.npy is byte-identical to the laptop's, or the raw file is identical (then only a warning).
set -euo pipefail
H=~/cpgpt; G=$H/geneEXPLORER; mkdir -p "$G"
URL=https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HumanMethylation450.gz
raw_exp=$(awk '$2=="raw"{print $1}' $H/expected_md5.txt); beta_exp=$(awk '$2=="beta"{print $1}' $H/expected_md5.txt)
if [ ! -f "$G/HumanMethylation450_BRCA" ]; then
  wget -q -O "$G/HumanMethylation450_BRCA.gz" "$URL"
  ls -l "$G/HumanMethylation450_BRCA.gz"
  gunzip -f "$G/HumanMethylation450_BRCA.gz"
fi
raw_md5=$(md5sum "$G/HumanMethylation450_BRCA" | cut -d' ' -f1)
echo "raw rows (excl. header): $(($(wc -l < "$G/HumanMethylation450_BRCA") - 1)); raw md5 $raw_md5 (laptop $raw_exp)"
[ -L $H/input ] || { rmdir $H/input 2>/dev/null || true; mkdir -p $H/main_exp/cpgpt/input; ln -sfn $H/main_exp/cpgpt/input $H/input; }
cd $H/main_exp && ../.venv/bin/python cpgpt/prepare_input.py | tail -3
beta_md5=$(md5sum $H/input/beta.npy | cut -d' ' -f1)
echo "beta.npy md5 $beta_md5 (laptop $beta_exp)"
printf 'raw %s %s\nbeta %s %s\n' "$raw_md5" "$([ "$raw_md5" = "$raw_exp" ] && echo MATCH || echo DIFFERENT)" \
  "$beta_md5" "$([ "$beta_md5" = "$beta_exp" ] && echo MATCH || echo DIFFERENT)" > $H/data_check.txt
cat $H/data_check.txt
if [ "$beta_md5" != "$beta_exp" ]; then
  [ "$raw_md5" = "$raw_exp" ] && echo "WARNING: raw identical but beta.npy bytes differ (npy header?)" \
    || { echo "ERROR: Xena file differs from the laptop copy and beta.npy differs"; exit 1; }
fi
