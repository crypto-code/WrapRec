# MMRec compass Report (Backbones wrapped by 'compass')

*Generated on: 2026-12-15 01:16:58* | *Device: NVIDIA CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition)* | *Mode: compass*

*Datasets: 1 | Models: 14 | Result rows: 14*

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
      <td rowspan="14" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">7/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:25:19</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0647</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1007</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1686</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0352</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0582</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">17/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:34:00</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0659</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0996</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1700</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0358</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0587</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">16/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:34:02</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0661</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1009</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1698</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0356</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0446</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0585</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">10/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:29:44</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0661</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1024</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1739</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0366</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0459</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0604</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">6/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:22:51</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0542</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0892</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1644</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0305</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0395</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0547</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">18/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:38:04</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0683</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1062</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1779</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0376</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0473</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0619</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">40/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:03:17</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0667</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1026</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1743</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0360</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0452</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0597</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">7/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:23:24</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0663</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0991</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1665</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0364</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0584</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">43/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">1:10:21</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0705</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1067</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1777</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0385</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0621</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">5/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:19:54</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0681</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1634</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0374</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0457</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0585</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">32/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:52:12</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0697</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1053</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1769</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0375</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0467</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0611</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">8/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:28:07</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0650</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1704</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0364</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0455</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0598</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">5/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:58:18</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0690</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1040</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1689</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0383</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0473</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0604</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">6/1000</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0:26:01</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #0366d6;">0.0640</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0972</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1631</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; color: #b08800;">0.0346</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0431</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0565</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #28a745;">✓ CONVERGED</td>
    </tr>
  </tbody>
</table>


## compass vs Baseline (test split)

Same model, same dataset, same hyperparameters; the baseline record is the raw run ([`baseline.md`](baseline.md)). R@20 higher in **14/14** cells. Paired significance tests: `python scripts/eval_significance.py --wrapper compass`.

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
      <th style="padding: 6px; border: 1px solid #444d56;">compass</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Baseline</th>
      <th style="padding: 6px; border: 1px solid #444d56;">compass</th>
      <th style="padding: 6px; border: 1px solid #444d56;">Δ</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td rowspan="14" style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; background-color: #e1e4e8;">BABY</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">BM3</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0857</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1007</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+17.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0370</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+20.3%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">DualGNN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0803</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0996</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+24.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0351</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0445</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.8%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">FREEDOM</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0977</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1009</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.3%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0417</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0446</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.0%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">GRCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0833</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1024</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+22.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0362</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0459</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.8%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">ItemKNNCBF</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0415</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0892</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+114.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0182</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0395</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+117.0%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">LGMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0998</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1062</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+6.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0441</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0473</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+7.3%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0946</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1026</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+8.5%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0414</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0452</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+9.2%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MMGCN</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0615</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0991</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+61.1%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0267</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+67.8%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MSCA</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1032</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1067</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0461</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0477</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.5%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">MVGAE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0735</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+36.6%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0319</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0457</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+43.3%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">PGL</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1013</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1053</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+3.9%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0448</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0467</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+4.2%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SLMRec</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0792</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1004</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.8%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0361</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0455</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+26.0%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">SMORE</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.1020</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.1040</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+2.0%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0454</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0473</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+4.2%</td>
    </tr>
    <tr style="background-color: #f6f8fa; color: #24292e;">
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: 600;">VBPR</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0718</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">0.0972</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+35.4%</td>
      <td style="padding: 8px; border: 1px solid #d1d5da;">0.0308</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #d73a49;">0.0431</td>
      <td style="padding: 8px; border: 1px solid #d1d5da; font-weight: bold; color: #22863a;">+39.9%</td>
    </tr>
  </tbody>
</table>
