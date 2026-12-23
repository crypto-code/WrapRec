# MMRec Significance: muse vs Baseline

*Generated on: 2026-12-15 01:25:42* | *Device: -*

*Per-user paired tests on the test split (same users, same checkpoints as the reports). p = paired Wilcoxon (two-sided); Holm-adjusted over all cells per metric; CI = paired bootstrap 95% CI of the relative gain; significant when Holm p < 0.05.*


## RECALL@20

Higher in **16/16** cells; significantly better: **16**, significantly worse: **0**.

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Baseline</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">muse</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Δ</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">95% CI (rel.)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Wilcoxon)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Holm)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="16" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0857</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0996</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+16.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+12.3%, +20.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0987</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1044</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+2.5%, +9.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0005</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0022</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0804</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0952</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+14.2%, +22.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0976</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1057</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+8.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+5.2%, +11.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1058</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+27.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+22.3%, +32.1%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0851</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+105.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+94.1%, +117.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0999</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1056</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+2.7%, +8.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0003</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0015</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0947</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1055</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+8.5%, +14.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0848</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0979</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+15.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+11.5%, +19.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0609</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0896</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+47.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+39.7%, +55.0%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1031</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1065</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+0.8%, +5.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0099</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0198</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0735</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0945</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+28.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+23.5%, +34.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1014</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1050</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+0.6%, +6.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0221</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0221</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0794</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0933</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+13.5%, +21.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1020</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.1059</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.2%, +6.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0053</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0160</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0895</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+24.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+18.9%, +30.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>


## NDCG@20

Higher in **16/16** cells; significantly better: **16**, significantly worse: **0**.

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Baseline</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">muse</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Δ</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">95% CI (rel.)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Wilcoxon)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">p (Holm)</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="16" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0434</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+13.3%, +21.5%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0435</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0469</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+4.7%, +11.1%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0351</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0420</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+19.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+15.5%, +23.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0463</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+8.2%, +14.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0464</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+28.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+23.5%, +33.3%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0369</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+102.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+91.2%, +115.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0441</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0465</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+2.8%, +8.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0414</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+8.6%, +13.9%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0431</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+16.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+12.5%, +20.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0265</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0395</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+49.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+41.0%, +57.8%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0471</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+2.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+0.2%, +4.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0344</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0344</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+27.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.9%, +33.6%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0469</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+4.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.8%, +7.4%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0001</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+15.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+11.6%, +19.2%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0470</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+1.0%, +5.9%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0063</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0126</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0308</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;">0.0394</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+28.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #22863a;">[+21.7%, +34.7%]</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold;"><1e-4</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ SIGNIFICANT</td>
    </tr>
  </tbody>
</table>
