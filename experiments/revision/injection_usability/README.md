# 诱发地震与注水数据

本次清点涉及 41 个新增场地或区域，36 个保留了配套注水记录，5 个因缺少独立水量通道移出。原始资料和出处在各目录的 `data/<名称>/raw/` 与 `sources.json`，共享原件放在相应的 `*_Inputs` 目录。[数据来源与预处理](../../../README_catalogs.md) · [逐目录清单](addition_water_inventory.csv)

| 用途 | 文件 | 使用口径 |
|---|---|---|
| 事件间隔分析 | [目录与切分计数](selected_datasets.csv)、[事件间隔表](selected_intervals.parquet) | 17 个目录，训练 93,457、验证 19,325、测试 20,672 个间隔。使用原处理版注水。 |
| 观察时间变化 | [36 页时间图](injection_event_timelines.pdf)、[图表核查](timeline_findings.md) | 按场地原始报告周期或指定显示窗口分箱，事件数使用震级筛选前的处理目录。 |
| 核对时钟 | [逐目录对时结果](clock_alignment.csv) | 区分 UTC、作业相对时钟、当地日历和日报截止时间。Rotokawa 小时级泵表的时区待核实。 |
| 研究注水缺口 | [修复版与证据说明](reconciled/README.md) | 保留实测、作者滤波、作业史停注和未知状态。修复版独立于上面的训练表和图。 |

## 预测样本

沿用各目录的时间切分和训练集震级门槛。入选条件是训练有效间隔超过 1,500，验证与测试均有覆盖。每行的 `origin` 为前一计分事件时间，`ts` 为目标时间，`water_time` 为预测起点前的注水时间，均以秒表示，具体时钟见 `clock`。数据满足 `water_time < origin < ts`。窗口内缺测、跨作业间断和并列事件按审核脚本处理。

`rate_m3_min` 表示实测流量或上一完整报告期的平均流量。对提供井数的申报，当期列名井都有效时才进入入选表，井集合可随月份变化。报告期末用于历史重建，监管申报的公开日期可能更晚。完整 TPP 似然另需使用实际连续观测窗口及末端生存积分。

## 复现

从仓库根目录运行。先用 Git LFS 取回数据，再按目录说明执行所需预处理。以下脚本读取已提交的处理表和清点清单。

```sh
git lfs pull
python scripts/data/audit_injection_usability.py
python scripts/data/audit_clock_alignment.py
python scripts/data/plot_injection_timelines.py
python scripts/data/check_occ_daily.py
python scripts/data/reconcile_missing_water.py
python scripts/data/read_occ_signed_archive.py
python scripts/data/check_signed_months.py
python scripts/data/check_daily_balance.py
python scripts/data/classify_occ_candidates.py
```

脚本依任务使用 pandas、NumPy、PyArrow、Matplotlib、h5py 、python-calamine 和 PyMuPDF。受理表逐月摘录及 18 份 PDF 原件保存在 [原件包](reconciled/occ_accepted_forms.zip)。`Paradox_changes.csv` 记录两轮核查之间的历史改动。
