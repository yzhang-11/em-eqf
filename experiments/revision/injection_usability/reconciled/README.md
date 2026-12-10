# 注水缺口核查与恢复
本目录使用 resolved_rate_m3_min（m³/min）或井表中的 resolved_volume_bbl（桶）。同一文件保留来源标记或覆盖井数。Oklahoma 只在 complete_listed_wells 为 True 时列名井齐报。区域水量仍按报告期结束后才可用。原训练集和旧图使用原处理版本。

Bedretto 的 original 表示原表已有值；author_filtered 表示同一作业、完全相同 UTC 时间戳的作者滤波版。该版本按作者 README 处理过负流量，其零值不能证明物理停泵，也不能保证在该时刻就可实时获得。不得把新增样本直接纳入实时预测验证。原数据 DOI 为 10.5281/zenodo.15670705。

Paradox Valley 逐日铺开原 CSV 的首末日期，仅将原本缺测、作业史支持停注且现有观测不冲突的日期标为 operation_history_zero。该判断只针对注水，压力仍留空。1992-11-17 有冲井记录，1993-09-20 至 10-03 有酸化作业；这类日期没有经核实的日均量，继续用 unknown。来源为 USBR Envirocorp 1995 年试验报告第 2 章、USBR TM 85-833000-2014-45，以及 2001 GWPC 会议的换泵记录。不同资料对 1996 年重启月份表述有差异，保留有争议边界。

Oklahoma 按 API 井号核对 OCC 1012D 日报与 1012A 月报。只接受全月每日有唯一有效值、日量之和精确等于一个有效月报候选的记录。其余值保留 unknown。区域月表包含部分井的已报总量；该值不能代替全区完整注水量。

复现时在 em_eqf 环境依次运行 scripts/data/check_occ_daily.py 和 scripts/data/reconcile_missing_water.py。范围为 Bedretto、Paradox Valley、Oklahoma EastCentral 和 WestCentral。

第二轮复核依据 USBR TM-86-68330-2020-07 附录 B 表 B-1、1995 年试验报告以及换泵作业记录，净增加 104 个作业史零值。表 B-1 将第二次试验开始日列为 1991-08-05，早期报告为 08-15，重叠有争议的日期恢复为缺失。逐日变化列在 Paradox_changes.csv；作业史零值为推定值，非流量计读数。冲井和酸化的作业信息单列在 operation_note。
Bedretto_additional_native_times.csv 是作者滤波版中位于对应缺口跨度内、原始表无相同时间戳的补充样本。用于不规则时间序列时按 hydraulic_record 和 UTC 时间合并；保留原样本时间。Oklahoma 的 ModifyDate 只记录修改时间，不能单凭最后修改行解决冲突。

第三轮核查。occ_missing_activity.csv 覆盖此前仍有争议的 1,974 个井月。上下界是已核计量盐水申报候选中的最小值和最大值，不能视为物理或统计置信界限。occ_accepted_forms.zip 含 18 份有匹配井月的受理表原件和逐月提取表，按井号、申报年、年总量核对。文档链接使用 https://public.occ.ok.gov/OGCDWebLink/DocView.aspx?dbid=0&repo=OCC&id= 加 entry_id。逐月交叉核验见 occ_signed_checks.csv。档案库检索覆盖 66 口目标井中的 64 口，另外两口查询超时，影像表单亦未全部结构化。Grant 等五区的日报与月报余额检验见 occ_daily_balance.csv。
