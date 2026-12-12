# CRAFT-MMRec Baseline Report (Raw Features)

*Generated on: 2026-11-11 21:55:55* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Mode: Raw*

*Datasets: 4 | Models: 21 | Result rows: 84*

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
      <td rowspan="21" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">132/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:43:09</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0551</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0857</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1502</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0292</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0501</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">17/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:03:13</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0336</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0546</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1013</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0180</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0234</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0328</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">60/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:22:21</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0637</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0987</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1655</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0346</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0436</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0571</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">63/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:13:06</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0507</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0803</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1403</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0275</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0351</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0472</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">110/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:25:40</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0618</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0977</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1662</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0324</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0556</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">50/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:11:49</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0533</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1409</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0285</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0479</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:00:16</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0267</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0651</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0144</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0231</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ COMPLETED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LATTICE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">104/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:43:22</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0538</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1446</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0290</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0491</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LayerGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">48/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:09:37</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0505</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0803</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0272</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0349</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0471</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">46/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:10:28</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0659</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0998</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1660</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0354</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0441</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0575</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LightGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">20/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:04:42</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0435</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0688</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1253</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0234</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0299</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0413</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">52/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:15:25</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0616</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0946</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1587</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0329</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0414</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0544</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">103/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:24:35</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0527</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0848</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1478</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0287</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0497</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">24/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:07:27</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0381</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1102</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0207</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0267</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">48/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:35:43</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0682</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1032</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1703</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0371</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0597</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">62/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:14:55</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0479</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0735</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1371</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0252</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0447</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">65/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:32:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0670</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1013</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1702</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0359</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0587</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SELFCFED_LGN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">50/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:06:53</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0413</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0620</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1034</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0229</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0283</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0367</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">23/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:05:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0540</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0792</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1277</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0296</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0361</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0460</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">61/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:54:27</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0668</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1020</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1695</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0363</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0591</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">76/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:11:52</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0443</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1305</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0237</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0308</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0427</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td rowspan="21" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">CLOTHING</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">156/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:32:15</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0612</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0980</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0226</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0276</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0349</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">18/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:07:07</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0187</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0283</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0450</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0105</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0129</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0163</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">66/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:47:09</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0635</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0935</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1464</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0349</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0425</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0531</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">94/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:33:41</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0421</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0628</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1017</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0227</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0280</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0357</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">167/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:25:41</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0906</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1443</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0331</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0405</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0511</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">33/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:15:08</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0428</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0654</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1049</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0225</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0283</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:01:10</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0495</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0751</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1038</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0256</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0321</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0381</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ COMPLETED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LATTICE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">11/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:21:32</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0466</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0688</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1086</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0256</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0313</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0392</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LayerGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">31/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:11:54</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0547</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0868</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0201</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0248</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0312</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">44/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:49:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0541</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0822</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1309</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0295</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0464</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LightGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">24/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:09:51</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0309</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0465</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0737</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0168</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0208</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0262</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">100/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:08:58</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0609</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0900</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1379</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0333</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0503</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">142/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:16:14</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0412</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0605</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0974</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0221</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0270</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0344</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">36/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:22:19</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0213</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0332</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0600</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0109</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0139</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0193</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">136/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2:15:30</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0628</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0922</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0342</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0528</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">88/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:40:28</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0281</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0434</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0749</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0147</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0186</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0249</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">66/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:06:56</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0703</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1042</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1579</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0382</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0468</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0576</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SELFCFED_LGN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">77/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:20:48</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0376</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0559</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0884</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0203</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0249</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0314</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">4/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:05:10</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0673</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1106</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0245</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0302</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0389</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">87/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:52:17</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0664</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0977</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1516</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0442</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0549</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">99/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:30:05</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0344</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0498</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0805</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0192</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0232</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0293</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="21" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">ELEC</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">73/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">4:38:58</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0433</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0637</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1009</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0244</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0297</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0373</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">11/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:30:47</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0235</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0363</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0621</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0126</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0159</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0211</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">45/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3:27:15</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0439</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0655</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1071</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0245</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0300</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0385</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">26/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2:02:33</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0352</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0529</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0875</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0198</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0243</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0314</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">129/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:48:51</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0375</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0574</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0968</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0205</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0256</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0336</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">23/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3:06:43</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0350</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0527</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0886</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0194</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0240</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0313</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:05:01</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0128</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0204</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0322</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0068</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0088</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0113</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ COMPLETED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LATTICE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">38/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2:31:53</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0380</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0570</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0935</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0214</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0263</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0337</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LayerGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">29/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:32:45</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0381</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0559</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0907</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0215</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0261</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0332</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">13/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:00:27</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0610</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1006</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0226</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0278</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0359</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LightGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">24/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:47:17</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0322</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0773</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0183</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0223</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0283</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">26/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2:23:18</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0418</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0619</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1003</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0235</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0286</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0365</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">105/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">4:20:40</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0379</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0572</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0958</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0208</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0258</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0336</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">5/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:19:36</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0207</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0333</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0592</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0110</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0142</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0195</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">32/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3:36:33</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0380</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0571</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0944</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0212</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0262</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0337</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">64/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">5:26:25</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0288</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0453</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0780</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0155</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0197</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0264</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">40/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">3:14:53</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0440</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0658</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1074</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0246</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0303</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0388</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SELFCFED_LGN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">74/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">2:24:10</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0230</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0359</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0601</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0121</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0154</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0204</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">9/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:42:25</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0440</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0659</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1058</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0247</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0304</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0385</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">12/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:31:22</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0424</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0631</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1025</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0237</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0290</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0371</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">9/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:36:10</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0137</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0241</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0456</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0066</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0093</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0137</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td rowspan="21" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">SPORTS</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">177/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:33:04</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0627</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0959</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1567</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0339</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0425</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0548</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">22/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:07:19</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0424</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0634</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1045</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0235</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0289</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0373</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">61/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:43:03</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0754</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1129</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1795</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0412</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0509</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0644</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">105/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:41:32</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0580</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0881</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0318</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0396</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0511</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">156/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:20:00</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0709</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1076</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1773</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0383</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0478</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0619</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">38/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:25:47</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0577</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0879</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1455</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0314</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0392</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0509</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:01:10</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0352</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0565</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0821</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0183</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0238</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0291</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ COMPLETED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LATTICE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">101/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:14:11</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0616</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0950</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1566</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0337</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0423</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0549</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LayerGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">59/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:17:44</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0593</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0885</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1434</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0395</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0506</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">52/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:54:55</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0720</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1089</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1742</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0390</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0485</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0618</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LightGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">49/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:12:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0513</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0792</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1302</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0284</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0356</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0459</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">73/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:40:58</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0719</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1071</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1717</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0384</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0475</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0606</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">131/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:02:51</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0571</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0896</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1494</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0313</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0397</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0518</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">33/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:14:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0363</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0592</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1061</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0190</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0249</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0344</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">101/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:44:32</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0762</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1147</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1848</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0410</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0509</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0651</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">69/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:33:24</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0466</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0728</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1258</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0247</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0314</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0422</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">61/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:54:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0787</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1172</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1861</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0427</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0526</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0666</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SELFCFED_LGN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">28/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:08:28</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0561</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0866</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1430</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0306</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0385</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0499</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">7/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:05:34</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0678</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1011</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1618</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0373</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0459</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0582</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">43/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:12:23</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0753</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1143</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1805</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0507</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0642</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #ffffff; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">187/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:51:09</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0555</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0853</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1416</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0298</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0375</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0489</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
  </tbody>
</table>
