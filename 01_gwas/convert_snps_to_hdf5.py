import ipyrad.analysis as ipa
import pandas as pd

# init a conversion tool
converter = ipa.vcf_to_hdf5(
    name="PanGen_BiSnps10permiss",
    data="/rds/user/rb996/rds-pangenome-GHSMn3VLKj4/002_Genomes/reassembled_thaliana/forpannagram/pannagram_out_reffree_v7/features/snp/snps_all.biallelic.10permiss.vcf.gz",
    ld_block_size=20000,
)

# run the converter
converter.run()
