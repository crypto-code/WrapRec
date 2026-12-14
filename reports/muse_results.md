# MMRec muse Report (Backbones wrapped by 'muse')

*Generated on: 2026-12-15 01:25:42* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Mode: muse*

*Datasets: 1 | Models: 16 | Result rows: 16*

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
      <td rowspan="16" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">83/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:54:17</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0636</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0996</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1665</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0342</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0434</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0569</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">25/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:22:00</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0700</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1044</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1760</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0381</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0470</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">38/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:24:32</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0621</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0953</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1638</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0335</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0420</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0558</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">44/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:35:41</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0682</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1057</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1778</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0368</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0463</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0608</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">31/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:20:57</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0678</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1057</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1757</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0463</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0605</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">12/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:12:05</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0532</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0851</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1575</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0286</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0369</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0515</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">26/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:31:38</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0680</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1054</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1764</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0369</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0465</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0608</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">34/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:35:09</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0674</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1055</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1755</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0363</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0602</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">70/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:45:21</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0632</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0979</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1686</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0342</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0431</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0574</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">24/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:19:29</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0591</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0903</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1579</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0317</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0397</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0534</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">23/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:27:14</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0702</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1065</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1770</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0378</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0471</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0614</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">43/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:28:14</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0579</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0945</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1617</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0312</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0542</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">40/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:34:46</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0694</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1050</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1771</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0377</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0469</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">28/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:24:08</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0618</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0932</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1585</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0335</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0416</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0548</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">50/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:17:33</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0691</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1059</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1774</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0375</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0470</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0614</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">16/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:55:27</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0580</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0895</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1600</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0313</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0394</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0536</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
  </tbody>
</table>


## muse vs Baseline (test split)

Same model, same dataset, same hyperparameters; the baseline record is the raw run ([`baseline.md`](baseline.md)). R@20 higher in **16/16** cells. Paired significance tests: `python scripts/eval_significance.py --wrapper muse`.

<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;">
  <thead>
    <tr style="background-color: #24292e; color: #ffffff;">
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Dataset</th>
      <th rowspan="2" style="padding: 8px; border: 1px solid #444d56;">Model</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #1f364d;">Recall@20</th>
      <th colspan="3" style="padding: 8px; border: 1px solid #444d56; background-color: #3b331f;">NDCG@20</th>
    </tr>
    <tr style="background-color: #2f363d; color: #ffffff;">
      <th style="padding: 6px; border: 1px solid #444d56;">Baseline</th>
      <th style="padding: 6px; border: 1px solid #444d56;">muse</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Baseline</th>
      <th style="padding: 6px; border: 1px solid #444d56;">muse</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="16" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0857</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0996</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+16.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0434</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.3%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DRAGON</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0987</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1044</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0436</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0470</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.8%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0803</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0953</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+18.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0351</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0420</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+19.7%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0977</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1057</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+8.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0463</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.0%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1057</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0463</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+27.9%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0851</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+105.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0369</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+102.7%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0998</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1054</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0441</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0465</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+5.4%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0946</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1055</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0414</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+11.4%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0848</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0979</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+15.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0431</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+16.5%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0903</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+46.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0267</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0397</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+48.7%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1032</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1065</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.2%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0471</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+2.2%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0735</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0945</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+28.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0407</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+27.6%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1013</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1050</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0469</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+4.7%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0792</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0932</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0361</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0416</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+15.2%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1020</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1059</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0470</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0895</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+24.7%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0308</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0394</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+27.9%</td>
    </tr>
  </tbody>
</table>
