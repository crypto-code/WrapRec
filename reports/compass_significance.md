# MMRec Significance: compass vs Baseline

*Generated on: 2026-12-15 01:16:58* | *Device: -*

*Per-user paired tests on the test split (same users, same checkpoints as the reports). p = paired Wilcoxon (two-sided); Holm-adjusted over all cells per metric; CI = paired bootstrap 95% CI of the relative gain; significant when Holm p < 0.05.*


## RECALL@20

Higher in **14/14** cells; significantly better: **12**, significantly worse: **0**.

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Baseline</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">compass</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Δ</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">95% CI (rel.)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Wilcoxon)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Holm)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="14" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0857</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1008</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+13.3%, +22.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0804</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+24.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+19.5%, +29.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0976</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1010</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #6a737d;">[-0.2%, +7.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1272</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.2544</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #6a737d;">· N.S.</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1026</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+23.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+18.6%, +28.1%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0890</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+114.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+102.9%, +127.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0999</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1061</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+6.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+3.1%, +9.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0001</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0006</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0947</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1024</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+8.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+5.1%, +11.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0609</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0984</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+61.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+53.8%, +70.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1031</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1067</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.4%, +5.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0012</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0049</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0735</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+36.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+31.1%, +42.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1014</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1052</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+0.9%, +6.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0105</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0314</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0794</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1001</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.3%, +30.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1020</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1043</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+2.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #6a737d;">[-1.2%, +5.9%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.2362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.2544</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #6a737d;">· N.S.</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0973</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+35.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+29.5%, +41.9%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>


## NDCG@20

Higher in **14/14** cells; significantly better: **13**, significantly worse: **0**.

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Baseline</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">compass</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Δ</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">95% CI (rel.)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Wilcoxon)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Holm)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="14" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+20.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+15.8%, +24.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0351</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.6%, +31.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0446</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+3.2%, +11.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0009</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0027</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0458</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.6%, +32.1%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0394</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+116.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+104.5%, +130.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0441</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0474</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+4.4%, +10.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0414</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0452</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+9.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+6.3%, +11.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0265</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0447</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+68.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+59.9%, +78.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.9%, +5.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0002</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0008</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0459</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+43.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+37.2%, +51.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0466</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.3%, +6.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0013</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0027</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+25.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.0%, +30.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0474</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+4.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+0.6%, +8.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1648</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1648</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #6a737d;">· N.S.</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0308</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0432</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+40.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+33.4%, +47.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>
