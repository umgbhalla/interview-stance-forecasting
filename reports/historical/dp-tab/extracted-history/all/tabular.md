> Historical TRAIN diagnostic. The hybrid is retired and appears only as a reference. Record intervals do not account for episode clustering.

# Tabular macro-F1 versus majority

138 validation records across expanding training windows. Each fold uses its own training majority. Brackets give 95% percentile intervals for model minus majority from 1,000 paired record resamples (seed 0). Records from the same episode can be correlated. Macro-F1 averages over stances present in gold or predictions per draw. Abstentions count as misses.

Twin | Macro-F1 | Δ macro-F1 [95% CI] | Accuracy | Δ accuracy [95% CI] | Abstentions
---|---:|---:|---:|---:|---:
random-forest | 0.1990 | +0.0477 [+0.0101, +0.0890] | 0.5217 | -0.0870 [-0.1667, -0.0072] | 0
tree | 0.1891 | +0.0377 [+0.0031, +0.0765] | 0.5507 | -0.0580 [-0.1232, +0.0002] | 0
hybrid-tree | 0.1891 | +0.0377 [+0.0031, +0.0765] | 0.5507 | -0.0580 [-0.1232, +0.0002] | 0
last-stance | 0.1854 | +0.0340 [-0.0196, +0.0719] | 0.4493 | -0.1594 [-0.2609, -0.0652] | 0
rulefit | 0.1641 | +0.0128 [-0.0327, +0.0589] | 0.3406 | -0.2681 [-0.3623, -0.1812] | 0
majority | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.6087 | +0.0000 [+0.0000, +0.0000] | 0
corels | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.6087 | +0.0000 [+0.0000, +0.0000] | 0
gosdt | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.6087 | +0.0000 [+0.0000, +0.0000] | 0
tabpfn | 0.1514 | +0.0000 [+0.0000, +0.0000] | 0.6087 | +0.0000 [+0.0000, +0.0000] | 0
fft | 0.0974 | -0.0540 [-0.1028, -0.0085] | 0.1594 | -0.4493 [-0.5435, -0.3551] | 0

## Accuracy by topic

Bold cells beat majority on this sample. Small topic counts make these comparisons exploratory.

Topic | n | last-stance | majority | tree | random-forest | fft | corels | rulefit | gosdt | tabpfn | hybrid-tree
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
Acting as a craft and career | 7 | 28.6% | 57.1% | 57.1% | 57.1% | 0.0% | 57.1% | 28.6% | 57.1% | 57.1% | 57.1%
Appeal or complexity of fictional characters | 9 | 55.6% | 66.7% | 66.7% | 55.6% | 0.0% | 66.7% | 0.0% | 66.7% | 66.7% | 66.7%
Artistic merit of a genre or story theme | 9 | 66.7% | 66.7% | 66.7% | 66.7% | 11.1% | 66.7% | 44.4% | 66.7% | 66.7% | 66.7%
Career opportunities and creative ambition | 2 | 0.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 0.0% | 50.0% | 50.0% | 50.0%
Character and integrity of individuals | 14 | 57.1% | 57.1% | 57.1% | 57.1% | 57.1% | 57.1% | 57.1% | 57.1% | 57.1% | 57.1%
Creative collaboration and trust on set | 4 | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 0.0% | 50.0% | 50.0% | 50.0%
Directing and production techniques | 6 | 33.3% | 66.7% | 66.7% | 66.7% | 16.7% | 66.7% | 33.3% | 66.7% | 66.7% | 66.7%
Fair pay and economic opportunity | 4 | 75.0% | 75.0% | 75.0% | 75.0% | 0.0% | 75.0% | 50.0% | 75.0% | 75.0% | 75.0%
Fame and public attention | 4 | **100.0%** | 0.0% | **100.0%** | **100.0%** | 0.0% | 0.0% | **100.0%** | 0.0% | 0.0% | **100.0%**
Friendship and mutual support | 3 | 33.3% | 33.3% | 33.3% | 0.0% | 33.3% | 33.3% | 0.0% | 33.3% | 33.3% | 33.3%
International aid and human rights | 20 | 10.0% | 75.0% | 15.0% | 15.0% | 10.0% | 75.0% | 5.0% | 75.0% | 75.0% | 15.0%
Marriage and romantic relationships | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **50.0%** | 0.0% | 0.0% | 0.0%
National security and intelligence | 1 | **100.0%** | 0.0% | 0.0% | **100.0%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0%
Parenting and family life | 3 | 33.3% | 33.3% | 33.3% | 33.3% | 0.0% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3%
Personal growth and coping with setbacks | 3 | 100.0% | 100.0% | 100.0% | 66.7% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0%
Political leadership and candidates | 6 | 16.7% | 66.7% | 66.7% | 66.7% | 0.0% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
Quality and fairness of media coverage | 3 | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3%
Quality of a film or show overall | 8 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 25.0% | 100.0% | 100.0% | 100.0%
Skill of directors and other filmmakers | 6 | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
Studio economics and commercial pressures | 2 | 0.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0%
Talent or performance of an actor | 6 | 50.0% | 66.7% | 66.7% | 66.7% | 50.0% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
War and military intervention | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0%
Writing and adapting stories | 3 | 0.0% | 33.3% | 33.3% | 33.3% | 0.0% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3%
other | 10 | 70.0% | 70.0% | 70.0% | 70.0% | 10.0% | 70.0% | 20.0% | 70.0% | 70.0% | 70.0%

## Missing M5 quote inputs by fold

- Fold 1 fit had 87 missing inputs out of 213.
- Fold 1 predict had 0 missing inputs out of 91.
- Fold 2 fit had 87 missing inputs out of 304.
- Fold 2 predict had 0 missing inputs out of 33.
- Fold 3 fit had 87 missing inputs out of 337.
- Fold 3 predict had 0 missing inputs out of 14.
