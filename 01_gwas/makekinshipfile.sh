plink2 --vcf ../pangen_snps/snps_all.biallelic.10permiss.vcf.gz \
  --double-id \
  --allow-extra-chr \
  --set-missing-var-ids '@:#' \
  --snps-only just-acgt \
  --max-alleles 2 \
  --mac 5 \
  --make-pgen --out geno

plink2 --pfile geno --distance square ibs --out kin
