# CRAFT-MMRec CRAFT Report (OC-BASA Features + Freq-SAPF Prior Fusion)

*Generated on: 2026-12-13 08:43:48* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Mode: Craft*

*Datasets: 1 | Models: 1 | Result rows: 1*

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Epochs</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Time</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Recall</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">NDCG</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Status</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">@10</th>
      <th style="padding: 6px; border: 1px solid #444d56;">@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">@50</th>
      <th style="padding: 6px; border: 1px solid #444d56;">@10</th>
      <th style="padding: 6px; border: 1px solid #444d56;">@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">@50</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:02:45</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0338</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0492</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1097</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0189</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0229</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0348</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
  </tbody>
</table>


## CRAFT vs Raw (test split)

Same model, same dataset, same hyperparameters; the raw record is the baseline run ([`baseline_report.md`](baseline_report.md)). R@20 higher in **1/1** cells. α = softplus(b) is the prior weight at an item degree of 30 and ω the learned frequency slope (α_i = softplus(b + ω φ_i), φ_i > 0 for tail items); α tail / head are the mean α_i of items with degree < 30 / >= 30. Paired significance tests: [`improvement_significance.md`](improvement_significance.md).

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Recall@20</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">NDCG@20</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #3d1f33;">Freq-SAPF Gate</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">CRAFT</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">α</th>
      <th style="padding: 6px; border: 1px solid #444d56;">ω</th>
      <th style="padding: 6px; border: 1px solid #444d56;">α tail</th>
      <th style="padding: 6px; border: 1px solid #444d56;">α head</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0492</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0229</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.395</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">-0.039</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.378</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.404</td>
    </tr>
  </tbody>
</table>
