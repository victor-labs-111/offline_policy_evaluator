# data

Not committed (large). Open Bandit Dataset, full size version 1.0
(`VERSION`: "08/18/2020 Open Bandit Dataset 1.0"), licence CC BY 4.0,
Saito et al. 2020 (arXiv:2008.07146).

    curl -L -o data/open_bandit_dataset.zip https://research.zozo.com/data_release/open_bandit_dataset.zip
    # sha256 e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78 (412,931,917 bytes)
    cd data && unzip open_bandit_dataset.zip 'open_bandit_dataset/random/men/*' 'open_bandit_dataset/bts/men/*'

Only the men campaign is used for now.
