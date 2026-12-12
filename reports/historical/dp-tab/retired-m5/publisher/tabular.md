> Historical TRAIN diagnostic. The hybrid is retired and appears only as a reference. Record intervals do not account for episode clustering.

# Tabular macro-F1 versus majority

156 validation records across expanding training windows. Each fold uses its own training majority. Brackets give 95% percentile intervals for model minus majority from 1,000 paired record resamples (seed 0). Records from the same episode can be correlated. Macro-F1 averages over stances present in gold or predictions per draw. Abstentions count as misses.

Twin | Macro-F1 | Δ macro-F1 [95% CI] | Accuracy | Δ accuracy [95% CI] | Abstentions
---|---:|---:|---:|---:|---:
tree | 0.2211 | +0.0727 [+0.0267, +0.1294] | 0.5833 | -0.0064 [-0.0577, +0.0449] | 0
hybrid-tree | 0.2211 | +0.0727 [+0.0267, +0.1294] | 0.5833 | -0.0064 [-0.0577, +0.0449] | 0
random-forest | 0.2204 | +0.0721 [+0.0237, +0.1298] | 0.5513 | -0.0385 [-0.1026, +0.0258] | 0
last-stance | 0.1833 | +0.0349 [-0.0020, +0.0722] | 0.4231 | -0.1667 [-0.2564, -0.0769] | 11
rulefit | 0.1569 | +0.0085 [-0.0325, +0.0540] | 0.3654 | -0.2244 [-0.3014, -0.1410] | 0
majority | 0.1484 | +0.0000 [+0.0000, +0.0000] | 0.5897 | +0.0000 [+0.0000, +0.0000] | 0
corels | 0.1484 | +0.0000 [+0.0000, +0.0000] | 0.5897 | +0.0000 [+0.0000, +0.0000] | 0
gosdt | 0.1484 | +0.0000 [+0.0000, +0.0000] | 0.5897 | +0.0000 [+0.0000, +0.0000] | 0
tabpfn | 0.1484 | +0.0000 [+0.0000, +0.0000] | 0.5897 | +0.0000 [+0.0000, +0.0000] | 0
fft | 0.1353 | -0.0131 [-0.0605, +0.0327] | 0.2179 | -0.3718 [-0.4615, -0.2756] | 0

## Accuracy by topic

Bold cells beat majority on this sample. Small topic counts make these comparisons exploratory.

Topic | n | last-stance | majority | tree | random-forest | fft | corels | rulefit | gosdt | tabpfn | hybrid-tree
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
Acting as a craft and career | 13 | 23.1% | 69.2% | 69.2% | 69.2% | 15.4% | 69.2% | 38.5% | 69.2% | 69.2% | 69.2%
Appeal or complexity of fictional characters | 12 | 25.0% | 66.7% | 66.7% | 50.0% | 25.0% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
Artistic merit of a genre or story theme | 7 | 57.1% | 57.1% | 57.1% | 57.1% | 28.6% | 57.1% | 28.6% | 57.1% | 57.1% | 57.1%
Career opportunities and creative ambition | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0%
Character and integrity of individuals | 9 | 55.6% | 55.6% | 11.1% | 55.6% | 55.6% | 55.6% | 11.1% | 55.6% | 55.6% | 11.1%
Civility in political debate | 6 | 66.7% | 66.7% | 66.7% | 66.7% | 0.0% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
Creative collaboration and trust on set | 4 | 75.0% | 75.0% | 75.0% | 50.0% | 25.0% | 75.0% | 50.0% | 75.0% | 75.0% | 75.0%
Directing and production techniques | 14 | 28.6% | 57.1% | 57.1% | 57.1% | 28.6% | 57.1% | 35.7% | 57.1% | 57.1% | 57.1%
Fair pay and economic opportunity | 2 | **50.0%** | 0.0% | **50.0%** | **50.0%** | 0.0% | 0.0% | **50.0%** | 0.0% | 0.0% | **50.0%**
Fame and public attention | 4 | **100.0%** | 0.0% | **100.0%** | **100.0%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **100.0%**
Friendship and mutual support | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 50.0% | 50.0%
International aid and human rights | 5 | 0.0% | 80.0% | 80.0% | 80.0% | 0.0% | 80.0% | 80.0% | 80.0% | 80.0% | 80.0%
Marriage and romantic relationships | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **50.0%** | 0.0% | 0.0% | 0.0%
National security and intelligence | 1 | **100.0%** | 0.0% | 0.0% | 0.0% | **100.0%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0%
Parenting and family life | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0%
Party loyalty and partisanship | 3 | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% | 66.7%
Political leadership and candidates | 5 | **40.0%** | 20.0% | **40.0%** | 20.0% | 0.0% | 20.0% | **60.0%** | 20.0% | 20.0% | **40.0%**
Public spending and taxation | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 50.0% | 50.0%
Quality and fairness of media coverage | 5 | 20.0% | 40.0% | 20.0% | 20.0% | 0.0% | 40.0% | 20.0% | 40.0% | 40.0% | 20.0%
Quality of a film or show overall | 13 | 7.7% | 69.2% | 53.8% | 7.7% | 7.7% | 69.2% | 23.1% | 69.2% | 69.2% | 53.8%
Skill of directors and other filmmakers | 6 | 66.7% | 83.3% | 83.3% | 83.3% | 33.3% | 83.3% | 83.3% | 83.3% | 83.3% | 83.3%
Studio economics and commercial pressures | 3 | 0.0% | 33.3% | 33.3% | **66.7%** | 0.0% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3%
Talent or performance of an actor | 12 | 83.3% | 83.3% | 83.3% | 83.3% | 58.3% | 83.3% | 25.0% | 83.3% | 83.3% | 83.3%
Value of historical accuracy and research | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0%
War and military intervention | 5 | 0.0% | 40.0% | 40.0% | 40.0% | 0.0% | 40.0% | 0.0% | 40.0% | 40.0% | 40.0%
Writing and adapting stories | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0%
other | 16 | 68.8% | 68.8% | 68.8% | 68.8% | 6.2% | 68.8% | 25.0% | 68.8% | 68.8% | 68.8%

## Missing M5 quote inputs by fold

- Fold 1 fit had 83 missing inputs out of 138.
- Fold 1 predict had 5 missing inputs out of 52.
- Fold 2 fit had 88 missing inputs out of 190.
- Fold 2 predict had 6 missing inputs out of 37.
- Fold 3 fit had 94 missing inputs out of 227.
- Fold 3 predict had 0 missing inputs out of 67.
