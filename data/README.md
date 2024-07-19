# data

Not committed (large). Open Bandit Dataset, full size version 1.0
(`VERSION`: "08/18/2020 Open Bandit Dataset 1.0"), licence CC BY 4.0,
Saito et al. 2020 (arXiv:2008.07146).

    curl -L -o data/open_bandit_dataset.zip https://research.zozo.com/data_release/open_bandit_dataset.zip
    # sha256 e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78 (412,931,917 bytes)
    cd data && unzip open_bandit_dataset.zip 'open_bandit_dataset/random/men/*' 'open_bandit_dataset/bts/men/*'

Only the men campaign is used (the full archive unpacks to 11.7 GB):

    random/men/men.csv  c4b6f65e62bf2c683914703ab6b875cc3e1b4ef0403a5779f548f5578cc34d6d  452,949 rows
    bts/men/men.csv     f116bb11bd0b18f02ca69d313c790c63c006728b3fae28a562d7309e20a0e4b5  4,077,727 rows
