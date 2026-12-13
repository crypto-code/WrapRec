# CRAFT-MMRec Improvement Significance (CRAFT vs Raw, test split)

*Generated on: 2026-12-13 09:06:07* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Base: `raw`* | *Treatment: `craft`* | *Split: test*

*Datasets: 1 | Models: 3 | Pairs: 3 | Significant R@20 gain (Holm): 3/3 | Significant NDCG@20 gain (Holm): 3/3 | Pooled models significant: 3/3*

Paired per-user comparison of the **Raw** and **CRAFT** arms of every saved best checkpoint (seed 999) on the **test** split ([`baseline_report.md`](baseline_report.md), [`craft_report.md`](craft_report.md)); each checkpoint is reloaded with the config stored in it and scored once. Tests: two-sided paired Wilcoxon signed-rank; paired bootstrap 95% CI of the relative gain (10,000 resamples); exact McNemar on Hit@20 (users lost / won by the treatment); Holm over all 3 (model, dataset) pairs per metric. Pooled per model: stratified sign-flip permutation of the mean relative R@20 gain across datasets (10,000 permutations, users are only exchanged with themselves), Holm over models. Verdict: ✓ SIGNIFICANT when the Holm-adjusted p < 0.05 and the gain is positive, ✗ WORSE when significant and negative, · N.S. otherwise. Produced by `python main.py --craft` (`run_craft.sh`) after training, or by `python eval_significance.py -m all -d all --base raw --treat craft`; every run adds its pairs to `reports/significance_history.json` and this report is rebuilt from all stored pairs.

## Per (Model, Dataset)

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Users</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Recall@20 (test)</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">Significance (R@20)</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">NDCG@20 (test)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">95% CI</th>
      <th style="padding: 6px; border: 1px solid #444d56;">p Wilcoxon</th>
      <th style="padding: 6px; border: 1px solid #444d56;">p Holm</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Lost / Won</th>
      <th style="padding: 6px; border: 1px solid #444d56;">p McNemar</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">95% CI</th>
      <th style="padding: 6px; border: 1px solid #444d56;">p Holm</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="3" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0980</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+13.4%, +22.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">503 / 820</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+20.7%, +30.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0492</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+14.7%, +22.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">56 / 230</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.3%, +30.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0958</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+33.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+27.1%, +40.1%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">619 / 1,118</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+47.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+40.1%, +56.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>

## Summary per Dataset

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Pairs</th>
      <th colspan="2" style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">Significant Gain (Holm)</th>
      <th colspan="2" style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">Wins</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">R@20 CI > 0</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Median Relative Gain</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Min ΔR@20</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Max p Holm (R@20)</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">R@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">NDCG@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">NDCG@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@10</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">NDCG@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@50</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+22.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">ALL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">3/3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+22.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
    </tr>
  </tbody>
</table>

## Pooled per Model (All Datasets)

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th style="padding: 8px; border: 1px solid #444d56;">Datasets</th>
      <th style="padding: 8px; border: 1px solid #444d56;">Users</th>
      <th style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Mean Relative R@20 Gain</th>
      <th style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">p Permutation</th>
      <th style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">p Holm</th>
      <th style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0003</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0003</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">19,445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+33.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0003</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>

## Recall@20 by Test-Item Popularity

Recall@20 restricted to the test items of one stratum of the train-split item degree: tail = degree <= 5, head = top 20% of the degrees of items seen in train, mid = the rest. Users without a test item in the stratum are dropped; the user count of each stratum (tail / mid / head) is under the dataset name. The CI is the paired bootstrap 95% interval of the relative gain (10,000 resamples).

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Tail (degree <= 5)</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #1f3d2b;">Mid</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">Head (top 20%)</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">95% CI</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">95% CI</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">95% CI</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="3" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY<br><sub>2,242 / 6,165 / 12,017</sub></td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0085</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0212</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+150.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+75.0%, +304.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0224</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0372</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+65.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+43.0%, +93.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1264</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1418</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+12.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+8.0%, +16.6%]</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0475</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+0.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #6a737d;">[-6.5%, +8.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0473</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0509</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+2.5%, +13.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0376</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0489</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+30.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+23.7%, +37.3%]</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0036</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0256</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+618.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+319.2%, +1766.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0069</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0365</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+429.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+305.9%, +635.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1168</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1380</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+12.7%, +24.0%]</td>
    </tr>
  </tbody>
</table>
