# CRAFT-MMRec Alignment Report (cluster-aware OC-BASA features + prior)

*Generated on: 2026-12-13 02:14:17* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Mode: CRAFT*

*Datasets: 3 | Probes: Recall@20 on held-out train items | OC-BASA beats raw: hybrid probe 3/3, prior side 2/3 | Clusters used (K > 1): 0/3*

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th colspan="2" style="padding: 8px; border: 1px solid #444d56;">Chosen β</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56;">Clusters</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Hybrid Probe R@20</th>
      <th colspan="4" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Prior Probe R@20</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Prior Recipe</th>
      <th colspan="2" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">Prior Alone (val)</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">Text</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Image</th>
      <th style="padding: 6px; border: 1px solid #444d56;">K</th>
      <th style="padding: 6px; border: 1px solid #444d56;">K_eig</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@20 (K=1 -> K)</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">OC-BASA</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ vs Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">EASE</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Raw Side</th>
      <th style="padding: 6px; border: 1px solid #444d56;">OC-BASA Side</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ vs Raw</th>
      <th style="padding: 6px; border: 1px solid #444d56;">R@20</th>
      <th style="padding: 6px; border: 1px solid #444d56;">N@20</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.5</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">5</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0769 -> 0.0769</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0766</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0769</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+0.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0665</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0792</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0832</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">τ90 η2 w0.5 βi0.5 K1 m0.5 c400</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0991</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0457</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">CLOTHING</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.5</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0749 -> 0.0749</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0745</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0749</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+0.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0381</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0838</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0837</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #cb2431;">-0.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">τ30 η1 w0.8 βi0 K1 m1 c200</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0981</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0452</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="1" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">SPORTS</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.25</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0874 -> 0.0874</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0871</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0874</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+0.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0736</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0962</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0968</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+0.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">τ30 η1 w0.8 βi0.5 K1 m0.5 c200</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1118</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0545</td>
    </tr>
  </tbody>
</table>


**OC-BASA per-direction blend weights β_k = β (1 - S_k2 / S_12)** over the retained content directions (k = 1 is the leading direction, kept exactly):

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th style="padding: 8px; border: 1px solid #444d56;">Modality</th>
      <th style="padding: 8px; border: 1px solid #444d56;">β</th>
      <th style="padding: 8px; border: 1px solid #444d56;">Rank r</th>
      <th style="padding: 8px; border: 1px solid #444d56;">β_k at k = (index: weight)</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="2" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">text</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">358</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.00, 3: 0.00, 5: 0.00, 9: 0.00, 17: 0.00, 33: 0.00, 65: 0.00, 129: 0.00, 257: 0.00, 358: 0.00</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da;">image</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.5</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3606</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.06, 3: 0.14, 5: 0.23, 9: 0.32, 17: 0.40, 33: 0.45, 65: 0.48, 129: 0.49, 257: 0.49, 513: 0.50, 1025: 0.50, 2049: 0.50, 3606: 0.50</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td rowspan="2" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">CLOTHING</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">text</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">357</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.00, 3: 0.00, 5: 0.00, 9: 0.00, 17: 0.00, 33: 0.00, 65: 0.00, 129: 0.00, 257: 0.00, 357: 0.00</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da;">image</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.5</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3826</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.21, 3: 0.29, 5: 0.36, 9: 0.40, 17: 0.45, 33: 0.47, 65: 0.49, 129: 0.49, 257: 0.50, 513: 0.50, 1025: 0.50, 2049: 0.50, 3826: 0.50</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="2" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">SPORTS</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">text</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">360</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.00, 3: 0.00, 5: 0.00, 9: 0.00, 17: 0.00, 33: 0.00, 65: 0.00, 129: 0.00, 257: 0.00, 360: 0.00</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da;">image</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.25</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3781</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1: 0.00, 2: 0.06, 3: 0.10, 5: 0.12, 9: 0.18, 17: 0.21, 33: 0.23, 65: 0.24, 129: 0.25, 257: 0.25, 513: 0.25, 1025: 0.25, 2049: 0.25, 3781: 0.25</td>
    </tr>
  </tbody>
</table>
