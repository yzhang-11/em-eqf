# em_eqf 地震目录来源与处理

新增诱发地震数据的使用入口见[目录清单、注水时间图、对时核查与缺失值修复](experiments/revision/injection_usability/README.md)。


## 再新增 5 个训练事件数大于 1,000 的区域

2026-11-18 本轮新增 5 个区域，目前这一轮扩充系列共有 12 个区域满足训练事件数严格大于 1,000。所有数量均在实际注水观测期配对、去除同刻歧义、按训练前缀估计 MAXC，并严格取 M > Mc 后计算。沿用 70% / 15% / 15% 时间顺序切分。

| 新增区域 | 配对事件 | Mc | 训练 | 验证 | 测试 | 报量井或许可 | 注水分辨率 |
|---|---:|---:|---:|---:|---:|---:|---|
| Texas_Culberson | 17,867 | 1.65 | 9268 | 1764 | 1218 | 174 | 月 |
| Texas_Martin | 3,793 | 1.15 | 1879 | 173 | 171 | 453 | 月 |
| Texas_Scurry_Fisher_Mitchell | 2,667 | 1.55 | 1059 | 222 | 121 | 283 | 月 |
| Texas_EagleFord | 3,609 | 1.55 | 1960 | 303 | 252 | 406 | 月 |
| Texas_Midland_FiveCounties | 3,136 | 1.25 | 1350 | 150 | 156 | 1549 | 月 |

### 区域与共同来源

5 个得克萨斯区域共享 TexNet 人工复核且终审的地震目录（2017–2025）、RRC H-10 实测月报和 Census 县界。Culberson、Martin 各为单县，Scurry–Fisher–Mitchell 为相邻三县，Eagle Ford 采用 Karnes、Atascosa、Wilson、Frio、Gonzales、Live Oak、McMullen、DeWitt、La Salle 九县的空间并集。Midland 五县组由 Midland、Ector、Andrews、Howard、Glasscock 构成，单独划出的 Martin 县从该组排除。地震与井均按同一边界选择。[TexNet 数据服务](https://maps.texnet.beg.utexas.edu/arcgis/rest/services/catalog/TexNetCatalog/MapServer/0) · [RRC H-10 月报](https://data.texas.gov/d/qq2j-f2zm)

Eagle Ford 存在压裂、处置和开采等多种活动，公开处置井报量覆盖其中的处置注水部分。逐事件与某口井的因果对应关系尚未建立。Grady–Canadian 候选区在匹配实测注水覆盖后只有 1,427 个事件，无法满足训练门槛，本轮未计入新增 5 区。[Eagle Ford 研究](https://www.research-collection.ethz.ch/entities/publication/60fb133d-2c3c-4c44-8e9e-67344b7cdc26)

### 预处理与复现

处理表保留物理单位与原始震级，切分边界和 Mc 写入每区摘要。H-10 仅选处置类型 1/2 且该月气体量为零的记录，保留当前井主表中的处置许可作为固定候选集合；缺报、负值、相互冲突的井月报量保留缺失。区域报量为实际已报量之和，报送井数逐期保留。UTC 的注水时间戳标在已结束的日/月报告期末，实际申报延迟未知。月报没有转成分钟插值序列。

在项目环境运行 `python scripts/data/prepare_water_expansion.py` 重建这 5 区，也可用 `--dataset` 指定单区。脚本复用 `prepare_water_regions.py` 的空间配对、缺测处理、切分和 MAXC 实现，训练事件数少于 1,001 时直接报错。原件校验覆盖新 77 份 TexNet/RRC/Census 快照。[新原件来源与校验值](data/TexNet_Disposal_Inputs/sources.json) · [配对检查](data/TexNet_Disposal_Inputs/pairing_audit.json)

新增 5 区与原区域合并后，事件 ID 和井／许可 ID 的跨区重复数均为 0。时间相差不超过 10 秒且经纬两方向各不超过约 10 km 的跨区候选共 0 对，逐条明细见配对检查。共享台网或相邻产区的区域在评估跨场地泛化时应成组留出。

## 按训练事件数大于 1,000 扩充

2026-11-18 更新。继续采用原先的 70% / 15% / 15% 时间顺序切分和训练侧 MAXC，入选门槛改为严格高于 Mc 的训练事件数大于 1,000。下面 7 区符合这一口径。其余已有目录继续保存。

| 数据集 | 训练 | 验证 | 测试 | Mc |
|---|---:|---:|---:|---:|
| Kansas_Harper_Sumner | 1975 | 428 | 440 | 1.55 |
| Oklahoma_Garfield | 1037 | 41 | 19 | 2.25 |
| Oklahoma_Grant | 1938 | 223 | 59 | 2.25 |
| Oklahoma_Logan | 1203 | 201 | 34 | 2.15 |
| Oklahoma_Major | 1023 | 58 | 43 | 1.85 |
| Oklahoma_Woods | 1109 | 21 | 15 | 2.25 |
| Texas_Southern_Delaware | 2549 | 769 | 691 | 1.35 |

本轮新增 Woods 县，共 3,066 个配对事件、58 口有有效报量的井，3,287 个日记录。与其他俄克拉何马县共享 OGS/OCC 来源，新增事件标识和井标识跨区无重复。固定训练阈值后的验证、测试事件数量见上表。[原件与出处](data/US_Disposal_Inputs/sources.json)

另检索到 Bedretto Mzero/GTB.2024 地震与水力数据。ETH 数据接口本轮多次返回 HTTP 429，文件与训练样本数待验证。[水力数据](https://doi.org/10.3929/ETHZ-C-000793994) · [地震目录](https://doi.org/10.3929/ETHZ-C-000789401)

Rittershoffen 新的高分辨率目录也已检索到，但 CDGP 下载接口本轮连接超时，注水配对与训练计数待验证。[数据发布说明](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1738377/full)

## 有实测注水序列的新增区域目录

本批包括 10 个空间上分开的区域，来自三套地震与处置井数据来源。其中 8 个是俄克拉何马州的县，共享 OGS 台网与 OCC 报量制度。其余两个是堪萨斯 Harper–Sumner 和得克萨斯 Southern Delaware Basin。筛选门槛为注水有实测报告的日期或月份内，去除同刻歧义后，带震级事件数严格大于 1,500。该数在震级完备性筛选前统计。县域内地震和井按空间与时间配对，单个事件的致震井未经认定。

| 目录 | 注水记录时期与分辨率 | 有效井或许可数 | 配对事件 | 训练侧 Mc | 严格高于 Mc 的训练 / 验证 / 测试事件 |
|---|---|---:|---:|---:|---:|
| `Kansas_Harper_Sumner` | 2015–2021，84 月 | 55 | 3,179 | 1.55 | 1975 / 428 / 440 |
| `Oklahoma_Alfalfa` | 2015–2023，3,287 日 | 86 | 1,818 | 2.15 | 986 / 194 / 30 |
| `Oklahoma_Garfield` | 2015–2023，3,287 日 | 46 | 2,262 | 2.25 | 1037 / 41 / 19 |
| `Oklahoma_Grant` | 2015–2023，3,287 日 | 67 | 4,314 | 2.25 | 1938 / 223 / 59 |
| `Oklahoma_Logan` | 2015–2023，3,287 日 | 45 | 2,134 | 2.15 | 1203 / 201 / 34 |
| `Oklahoma_Major` | 2015–2023，3,287 日 | 5 | 2,097 | 1.85 | 1023 / 58 / 43 |
| `Oklahoma_Noble` | 2015–2023，3,287 日 | 52 | 2,282 | 2.25 | 811 / 13 / 9 |
| `Oklahoma_Pawnee` | 2015–2023，3,287 日 | 34 | 1,878 | 2.25 | 514 / 5 / 6 |
| `Oklahoma_Payne` | 2015–2023，3,287 日 | 73 | 1,531 | 2.25 | 687 / 42 / 11 |
| `Texas_Southern_Delaware` | 2017–2022，72 月 | 409 | 5,453 | 1.35 | 2549 / 769 / 691 |

### 处理和使用

- 10 区合计 26,948 个带震级的配对事件。逐区域调和标识后，跨区重复事件 ID 和井／许可 ID 均为 0。进一步按发震时间相差不超过 10 秒、经纬各方向相距约 10 km 查找跨区近邻，也没有候选。对既有注册表能够读取经纬度的 51 个不同源文件（涉及 53 个条目）检查了新区域的事件经纬度包围框，命中数为 0。仅含局部坐标的旧场地按地点核对。严格高于各自训练侧 Mc 后，10 区训练、验证和测试分别为 12,723、1,974、1,342 个事件。
- `data/<目录>/processed/` 包含逐事件表 `*_eq_processed.csv`、区域注水表 `*_inj_processed.csv`、逐井或逐许可原始分辨率表 `*_inj_by_well.csv` 及 `*_summary.json`。震级阈值、两个 UTC 切分时刻和各段可评分事件数均在摘要中。共享原件只存一份，各区域的 `sources.json` 列明用到的文件。[原始快照、下载查询与 SHA-256](data/US_Disposal_Inputs/sources.json)
- 切分沿用项目 EGS 数据的做法。按 UTC 排序，在震级筛选前冻结前 70% 和 85% 事件边界的相邻时间中点。仅训练前缀估计 MAXC，箱宽 0.1，实际评分用严格的 `magnitude > mc`。逐事件表保留阈值以下事件，可用摘要复现切分。同一目录内同秒或同刻而无法定序的并列事件整组剔除；原件保留全部记录。
- 日/月数据保留报送的液体体积（美制油桶）、有有效报量的井数和当期记录中出现的井数。逐井负值、缺报及冲突留空；区域总量只合计实际报告，真实零值保留。通过实际日历时长（含夏令时）换算区间平均 m³/min。区域统计按美国中部日历划分。`source_date` 为期初日期，`time_iso` 为期末排他边界的 UTC 时刻。用于时序预测时仅连接已结束的报告期；实际监管申报可能更晚，原数据无法还原实时可获日期。日、月报量没有插值成分钟或秒级流量。
- 俄克拉何马用同一套县界分别定位震中和井。OGS 的早期归档缺少逐条审核标志，明确标为 Preliminary 的记录已排除。后期小震的震级分布与早期不同。固定训练侧 Mc 后，Pawnee、Noble、Payne 的测试事件分别仅 6、9、11 个；单独报告其排名不稳健。评估跨场地泛化时，8 县宜按共同台网与区域分组留出，并留意毗邻的堪萨斯南部。[OGS 地震目录](https://www.ou.edu/ogs/research/earthquakes/catalogs) · [OCC 处置井报量](https://oklahoma.gov/occ/divisions/oil-gas/oil-gas-data.html)
- 堪萨斯只保留两县内经 ANSS 审核的地震。2015 井表缺少储层字段，限定井名明确标示处置、零气体注入，按完整 API 与坐标匹配 2016 年 Arbuckle 盐水处置许可，由此确定固定的 55 口井。该序列反映这批井的实际月报量。[USGS 区域研究](https://pubs.usgs.gov/publication/70195671) · [KGS 原始报量与字段](https://www.kgs.ku.edu/Magellan/Qualified/class2_db.html)
- 得克萨斯使用作者重定位目录及井清单，以 API 对照 RRC 许可，再取 H-10 月报。筛选处置类型 1/2 且无气体注入的许可月记录。作者表中的年度量未拆成月度；409 指有合格月报的许可数。[作者目录与井表](https://doi.org/10.5281/zenodo.13993061) · [H-10 月报](https://data.texas.gov/d/qq2j-f2zm) · [许可类型定义](https://rrc.texas.gov/media/qqbk0zhf/h-10_edi_filing_specs.pdf)
- 在完整项目环境执行 `python scripts/data/prepare_water_regions.py` 可校验 48 份原件并重建 11 个区域的处理表与切分摘要。使用 pandas、Shapely 2、openpyxl 和 python-calamine，另复用项目的 MAXC 实现。

### 已有 FORGE 2024 的秒级配对

原有 `FORGE2024_eq_processed.csv` 继续保存 2,900 个带震级事件。新表 `FORGE2024_eq_paired_processed.csv` 包含其中 1,912 个坐落在有效逐秒流量观测窗内的事件，可用 `hydraulic_record` 关联泵注表。注入表保留 16A 和 16B 两井的 187,390 个有效秒，13 个连续记录段中有 1 段无事件。Calfrac 的固定 MST 按 UTC−07 解码；采用原始净液体流量（bbl/min）与处理压力（psi），不跨缺测段补值。该补充与本批新增 10 区分列。重建命令为 `python scripts/data/prepare_induced_catalogs.py --dataset FORGE2024`。[作者地震目录](https://doi.org/10.5281/zenodo.12817881) · [原始泵注记录](https://doi.org/10.15121/2371032)

## 诱发地震观测目录与作业记录

每个数据集的 `data/<名称>/raw/` 保存发布方原件，`sources.json` 记录来源、署名、许可及 SHA-256。`processed/` 中的 `*_eq_processed.csv` 为逐事件表，`*_inj_processed.csv` 为配套注入观测，`*_summary.json` 记录筛选及缺测数。时间、震级、注入量按各来源的实际分辨率保留。运行 `python scripts/data/prepare_induced_catalogs.py` 可重新校验原件并生成处理表。

这批新增诱发目录以每个场地或发布目录至少 500 个有有效震级、可区分的事件为收录门槛，按震级截断前的记录计数。Newberry 2012（172）和浦项（98）已移出当前数据发布。缺震级事件仍可用于时间分析。下表只收录有配套注水时间序列的目录。

| 数据集 | 已入库事件（有震级） | 首末事件年份 | 可使用的作业记录 |
|---|---:|---|---|
| `Paradox_Valley`，美国科罗拉多州 | 5,341（5,341） | 1991–2013 | 6,815 条日均注入流量和地面压力记录 |
| `Aspo_HRL2015`，瑞典 Äspö 地下实验室 | 19,712（4,287） | 2015 | 六次水力压裂、七段记录，按秒汇总流量和区间压力 |
| `FORGE2024`，美国犹他州 | 2,900（2,900） | 2024 | 两口井秒级净注液流量与井口压力，1,912 个事件有同期泵注观测 |

- **Paradox Valley。** 美国垦务局原目录含 6,033 条。处理表采用注入年代的 a 级相对定位事件，按报告限定深度小于井口以下 8.5 km（井口海拔 1,540 m），保留 MD 和 ML 标签。日均流量按美制加仑换算，时间列保留来源日历日期，1 个缺流量日留空。震例的归因适用于注入区序列，位置等级表示定位方法。[原件与技术报告](https://www.usbr.gov/uc/progact/paradox/index.html) · [井口高程依据](https://www.usbr.gov/uc/DocLibrary/Reports/Paradox/uc-2024annualreport-paradoxvalleyseismicnetwork-508-20250800.pdf)
- **Äspö。** 连续声发射目录共 19,756 行。按 GFZ 字段说明从事件名读取 UTC；另一列的秒位与日期中的日相等，全表已逐行复核，其原值保留在处理表中。去掉 11 条完全重复行，剔除同一标识下相互冲突的 2 条记录，再选取水力记录覆盖的事件。缺相对声发射震级 MAE 的 15,425 个事件保留供时间分析。局部坐标为 Äspö96。每条流量仅汇总截至该秒的观测，记录各秒的采样数；发布方给出的水力记录绝对授时精度为 1 秒。[GFZ 数据](https://doi.org/10.5880/GFZ.2.6.2023.004) · [采集与实验说明](https://essd.copernicus.org/articles/16/295/2024/)

- **Utah FORGE 2024。** 采用地表地震台网和临时节点阵列发布的四月目录。震级按犹他大学台网 ML 标定，深度沿用作者局部基准。与 FORGE2022 为同场地不同期次，按场地留出时应放在同一组。[作者目录](https://doi.org/10.5281/zenodo.12817881)

## EGS Collab 诱发微震（美国 SURF，2018 年 5 月）

这是南达科他州同一地下实验场 E1-I 井 164 ft 段的五次水力刺激。五段共 662 个互不重复的带震级事件，统一存放在 `data/EGSCollab_E1/processed/`，场地计数为 1。地震来自 Schoenball 等的更新人工目录 v200629，泵注来自 Knox 等的原始记录。两份数据均采用 CC BY 4.0。震级字段是作者的相对震级 `mag_rel`，位置是矿区局部坐标。原始全目录共 1,932 条，两个缺失震级保留在原表中。[微震数据](https://doi.org/10.15121/1557417) · [泵注记录](https://doi.org/10.15121/1651116) · [试验时序和流量核对](https://doi.org/10.1029/2020JB020840)

| 数据集 | 联合观测窗内事件 | 默认 Mc | 训练 / 验证 / 测试计分事件 |
|---|---:|---:|---:|
| EGSCollab_522 | 38 | −4.25 | 16 / 4 / 5 |
| EGSCollab_523 | 138 | −4.45 | 75 / 17 / 19 |
| EGSCollab_524 | 298 | −4.25 | 163 / 38 / 35 |
| EGSCollab_525A | 75 | −4.25 | 32 / 9 / 9 |
| EGSCollab_525B | 113 | −4.35 | 68 / 17 / 16 |

每次刺激单独建序列。观测边界取公开波形文件时间与实测流量的交集，向内取整分钟。波形文件通常约每 34 秒一个，相邻文件起点间隔超过 50 秒即分段。524 取含主刺激的第二段，第一段是刺激前的单独记录。525B 的流量先于波形结束，仅使用共同覆盖段。这五段适合比较刺激期的条件预测；研究全期背景率时需要另建包含空段的观测窗。

按 UTC 排序后，在震级筛选前锁定事件数 70% 和 85% 处相邻事件的时间中点。各段仅用训练部分估计 MAXC（0.1 宽震级箱），沿用诱发目录严格大于 Mc 的筛选。小样本下该阈值是探索性估计。验证和测试可读取本段内此前的历史。做跨场地测试时五段应共同留出；同场地跨阶段试验也需在源训练段确定阈值，重新声明目标数据的使用范围。

522、523 使用 Quizix Flow，524、525A、525B 使用 Triplex Net Flow。分钟 t 的流量仅聚合 (t−60 秒, t] 内的观测，单位从 L/min 转成 m³/min；保留带符号读数与每分钟覆盖秒数。默认向模型提供物理流量，启用归一化后仅用训练时段拟合。局部 x/y/z 与定位质量字段保留在事件表。地理经纬度与海拔基准深度没有从局部坐标推算。

共享原件、下载链接、作者和 SHA-256 见 `data/EGSCollab_E1/sources.json` 及同目录的 `raw/`。泵注压缩包保留本次用到的三个完整原始 CSV 和仪器字典。运行 `python scripts/data/prepare_egs_collab.py` 可校验输入并在该场地目录重建五段事件表、分钟流量表和各段摘要。训练配置使用表中的数据集名，例如 `dataset=EGSCollab_524`。现有多区域 benchmark 的训练清单独立维护。

核查日期 2026-11-06。本文汇总项目扩充的区域目录、EarthquakeNPP 基准、历史实验输入，以及台湾、东安纳托利亚、智利与希腊研究目录。

远端项目在 `/root/autodl-tmp/em_eqf`。原始快照和较大的缓存存于 `/root/autodl-fs/em_eqf_catalogs`，项目通过 `data/<dataset>/` 下的软链接访问。下表记录数对应各批独立标准缓存。多区域实验实际使用的事件以其 `data/MultiRegion/catalogs/expanded_20261106/dataset.json` 为准。

## 目录完整性审计

2026-11-06 已复核 34 个目录条目和 27 个训练包配置，重点检查字段缺失、时间断档及震级完备性。审计报告含 NCEDC 的类型字段回补候选，以及 Montana、台湾 CWA、Chile Potin 等目录的空窗来源。远端报告位于 `experiments/revision/catalog_integrity_20261106/reports/`。[审计报告](experiments/revision/catalog_integrity_20261106/reports/audit_report_zh.md)

修复已另建版本。NCEDC 回补通过原质量门槛的 550 条记录，Montana 全时段统一用 ComCat 已复核地震，CWA 与 Potin 缩短早期观测窗口。另有 EAFZ 和 Santorini 的训练侧震级门槛对照及逐目录字段可用表。远端在 `experiments/revision/catalog_remediation_20261106/reports/`。[修复与复核报告](experiments/revision/catalog_remediation_20261106/reports/remediation_report_zh.md)

## 可直接下载的平台

| 平台 | 可以取得的数据与本次核查 |
|---|---|
| ISC Seismological Dataset Repository | 按地区、关键词或 DOI 找作者提交的事件目录，条目通常附文件、字段说明、论文和许可。西南挪威、Bitdalsvatn 已用该平台的 ZIP 建库，本轮西南挪威直链返回 HTTP 200。另有南部东非裂谷、死海断裂带和 Samos 余震目录可继续检查。[目录检索](https://www.isc.ac.uk/dataset_repository/search.php) · [西南挪威直链](https://download.isc.ac.uk/datarepository/marck_1.zip) |
| GFZ Data Services | 按 DOI 下载地学研究数据和字段说明。此前已获取 IPOC-Deep。另有 Sippl 等的北智利 2007–2021 目录，论文报告 182,847 条并标注采矿相关事件，本轮远端访问该条目下载页超时。[IPOC-Deep](https://dataservices.gfz.de/10.5880/fidgeo.2026.050/ipoc-deep-a-new-seismicity-catalog-for-northern) · [Sippl 数据条目](https://doi.org/10.5880/GFZ.4.1.2023.004) · [配套论文](https://doi.org/10.1016/j.jsames.2023.104326) |
| Caltech SCEDC 替代目录库 | 集中发布南加州 QTM、Hauksson 波形重定位及特定序列双差结果。1981–2025 Hauksson 文件的直链已实测 HTTP 200。它和 SCSN、QTM、White 的区域与年代有交集，使用时按留出时间及同震审计管理。[目录列表](https://scedc.caltech.edu/eq-catalogs/altcatalogs.html) · [Hauksson 数据文件](https://service.scedc.caltech.edu/ftp/catalogs/hauksson/Socal_DD/sc_1981_2025_1d_3d_gc_soda_noqb_10_1_SCSN.gc) |
| Zenodo | 在论文 Data Availability 查 DOI，进入条目后选择事件表并锁定版本。本轮从版本 `15910095` 下载 `events_catalog.csv`，验证 Zenodo 公布的 MD5，许可证为 CC BY 4.0。[东安纳托利亚版本](https://doi.org/10.5281/zenodo.15910095) · [事件表直链](https://zenodo.org/api/records/15910095/files/events_catalog.csv/content) |
| CWA 公开资料平台与 BSSA 补充材料 | 台湾官方历史年包与 Wu 等重定位 ZIP 均可直接下载。GDMS 短窗查询已验证返回小震，一年窗口返回登录要求。年度批量数据可用下表直链。[CWA 官方产品说明](https://www.cwa.gov.tw/Data/data_catalog/5-1-3.pdf) · [GDMS 下载页](https://gdms.cwa.gov.tw/catalogDownload.php) · [BSSA 作者附件](https://seismosoc.org/Publications/BSSA_html/bssa_98-3/2007166-esupp/) |

全球及区域查询可用 ISC Reviewed Bulletin、USGS ComCat/FDSN 和 EPOS 的 EMSC 参数服务。ISC Reviewed Bulletin 另提供逐月 ISF 文件，ISC-GEM 主目录提供整体 CSV，适合全球中强震用途。它们汇集多个观测网，跨源合并需要做事件匹配。[ISC Reviewed Bulletin](https://isc.ac.uk/iscbulletin/) · [ISC-GEM 下载](https://www.isc.ac.uk/iscgem/download.php) · [USGS FDSN](https://earthquake.usgs.gov/fdsnws/event/1/) · [EPOS 服务](https://www.epos-eu.org/tcs/seismology/data-services)

## 台湾与东安纳托利亚

| 标准目录 | 原始记录 | 标准记录 | 训练 / 验证 / 测试 | 数据下载 |
|---|---:|---:|---:|---|
| `Taiwan_CWA-Standard` | 73,729 | 40,693 | 24,942 / 4,897 / 10,854 | CWA 历史年包含 1990–2025 年 36 个 XML。[ZIP](https://cwaopendata.s3.ap-northeast-1.amazonaws.com/Earthquake/E-A0073-002.zip) |
| `Taiwan_Wu2008-Standard` | 267,211 | 33,011 | 24,546 / 4,533 / 3,932 | Wu 等发表的 1991–2005 年重定位年表，按实际 ZIP 逐年计数。[ZIP](https://seismosoc.org/Publications/BSSA_html/bssa_98-3/2007166-esupp/catalogs_1991-2005.zip) |
| `Turkiye_EAFZ-Standard` | 9,442 | 8,220 | 1,214 / 319 / 6,687 | Colavitti 等的 CASP/NLLoc 重定位研究目录。[固定版事件表](https://zenodo.org/api/records/15910095/files/events_catalog.csv/content) · [论文](https://essd.copernicus.org/articles/17/3089/2025/) |

- **台湾 CWA。** 逐年核对 XML 声明条数和 UTC 年界。将每条记录显式的 `+08:00` 转成 UTC。使用 1991–2025 年、ML≥3、源复核码 F、至少 8 台站、gap≤180°、RMS≤1 s、水平误差≤2 km、深度误差≤5 km。保留源质量等级与复核码。验证起点 2019-01-01，测试起点 2022-01-01。
- **台湾 Wu。** 通过集集和 2002 年花莲外海主震及 CWA 重叠记录核对源时钟，按 UTC 解析到百分之一秒。保留作者震级，使用 M≥2.5、A/B、自由深度、至少 8 台站以及与 CWA 相同的 gap、RMS 和误差门槛。验证起点 2002-01-01，测试起点 2004-01-01。
- **东安纳托利亚。** 与论文图 12 对照核对 UTC。使用重新标定的 ML≥2.5、至少 12 个 P/S 震相、gap≤180°、水平误差≤2 km、深度误差≤5 km。震相数和台站数分别解释。作者先按地面运动数据质量和震级范围选样，2023 年两次主震未纳入这份研究事件表。对时间、经纬度、深度和震级均完全相同的 8 组记录，按较小 AFAD ID 保留代表记录，全部源行及别名表另存。验证起点 2022-01-01，测试起点 2023-01-01，观测终点 2024-03-01。
- **同震与实验使用。** 在 2 秒、15 km、1 个震级单位的窗口内，两套台湾目录有 10,805 对候选。CWA、Wu 与旧 `ENPP_JapanDeprecated` 分别有 316、80 对候选。两套台湾目录适合作为同一区域的替代来源。东安纳托利亚从 2019 年开始，可独立做区域研究。现有多区实验的源训练在 2018-07-01 截止，源验证在 2019-01-01 截止。
- **验收。** 三套标准缓存均已逐事件对照物理字段与 UTC，验证 float64 间隔、三个计分集合和实际 DataLoader。旧窗口切分器会提示起始上下文或历史不足窗口，实际计分间隔检查通过。171 份既有保护文件哈希复核通过。

原始文件在 `/root/autodl-fs/em_eqf_catalogs/source_expansion_20261106/raw/`，名称分别为 `cwa_historical.zip`、`taiwan_wu_1991_2005.zip`、`eafz_events_catalog.csv`。Zenodo 元数据另存 `eafz_zenodo.json`。各目录的 `processed/normalized_all.parquet` 保存解析记录，`processed/quality_screened.parquet` 用于标准缓存。批次报告在 `experiments/revision/catalog_source_expansion_20261106/reports/`，包括 `sources.json`、`summary.json`、`overlap_candidates.csv`、`eafz_identical_physical_records.csv`。

## 智利与希腊 DOI 目录

| 标准目录 | 发布文件记录 | 标准记录 | 训练 / 验证 / 测试 | UTC 观测区间 |
|---|---:|---:|---:|---|
| `Chile_Potin-Standard` | 118,004 | 45,143 | 23,455 / 10,840 / 10,848 | `[2000-01-01, 2020-07-01)` |
| `Chile_Atacama-Standard` | 166,403 | 17,027 | 9,195 / 3,551 / 4,281 | `[2020-11-01, 2024-02-15)` |
| `Greece_WestHellenic-Standard` | 21,331 | 2,866 | 1,107 / 926 / 833 | `[2023-12-01, 2024-10-01)` |
| `Greece_SantoriniSwarm-Standard` | 25,484 | 13,036 | 6,447 / 4,673 / 1,916 | `[2025-02-05, 2025-03-01)` |

- **智利全国 Potin。** 下载作者发表版 ZIP，读取主事件表。保留原始震级类型码，清除空格后取本地震级 ML≥3、重定位 RMS≤0.5 s。用 Maule 与 Iquique 主震支持 UTC 解析。Illapel 主震在该文件中未匹配到。验证与测试起点为 2014-01-01、2017-01-01。[作者档案](https://zenodo.org/records/13146436)
- **智利阿塔卡马。** 本机代理从 Zenodo 下载完整 `catalog_temp.csv`，上传后按发布 MD5 复核。保留作者的四个自然事件分类及 GrowClust 重定位解，筛掉矿爆、气枪和疑似错定位。另要求至少 12 个震相、至少 5 个台站同时有 P 和 S、gap≤180°、水平和垂直不确定度分别≤2 和 5 km、ML≥1.5。验证与测试起点为 2022-07-01、2023-04-01。[作者档案](https://zenodo.org/records/15083298) · [目录方法](https://doi.org/10.1029/2025JB031256)
- **西希腊。** 使用作者最终 `catalog_NLL_SSST_coh.csv`。原文件两个椭圆轴列同名，逐行验证第一列较大，并用论文均值交叉确认。要求至少 16 个震相观测、gap≤240°、RMS≤0.35 s、较大椭圆轴及垂直误差≤5 km，固定 ML≥1.3。验证与测试起点为 2024-04-01、2024-07-01。[作者档案](https://zenodo.org/records/18833544) · [配套论文](https://doi.org/10.1029/2026GL122817)
- **Santorini–Amorgos。** 使用作者筛过的重定位 CSV，34 条时空锚点与 USGS UTC 一致，最大时差约 1.65 秒。只在 2 月 5–28 日密集震群段计分，要求 Mamp≥1.5、至少 12 个震相、gap≤180°、RMS≤0.35 s，水平与垂直不确定度分别≤2 和 5 km。验证与测试起点为 2025-02-12、2025-02-19。适用范围是短期震群。[作者档案](https://zenodo.org/records/23059305)

四套目录保留原始震级标度，门槛为固定研究筛选。各自通过作者文件校验、源与缓存物理字段对照、float64 计分间隔检查和真实 DataLoader 加载。智利两套的建模时间窗分开。西希腊和 Santorini 分别覆盖不同的观测窗和区域，希腊 NOA 的原时间覆盖问题另行记录。

原始文件与处理表位于 `/root/autodl-fs/em_eqf_catalogs/doi_expansion_20261106/`。四套逐目录报告位于 `experiments/revision/catalog_doi_expansion_20261106/reports/`。标准化入口为 `scripts/data/prepare_doi_expansion_20261106.py`，可传入表中去掉 `-Standard` 的目录名。

另已取得三份原档，暂作专项数据。死海断裂带 25,000 条为多机构统一震级汇编，包含转换震级及潜在矿区事件，需进一步核对分段覆盖和类型。玻利维亚 Cochabamba 的 ISF 有 438 个事件，来自 2022 年六个月的临时台网。Gakkel 海岭有 1,225 条，原表时区待核，深度集中在 10/20 km，且原表首年 2012 与网页标题 2013 存在差异。三份文件同在该批 `raw/` 下。[死海断裂带](https://doi.org/10.31905/UQUUGRGH) · [玻利维亚](https://doi.org/10.31905/CBEE1FOR) · [Gakkel](https://doi.org/10.31905/SMUPNWEP)

## 此前区域目录

| 目录 | 标准记录 | 筛选下限 | 下载来源与处理 |
|---|---:|---:|---|
| JMA Kyushu / West Honshu / East Honshu / Hokkaido | 6,851 / 3,252 / 80,931 / 10,245 | 3.0 | JMA 1998–2024 年度 `hYYYY.zip`，原件在 `data/JMA/raw/`。按 96 字节记录解码并将 JST 转 UTC。取气象厅自然地震、人工质量 K/k、有效定位方法，再以左闭右开的地理框分区。[年度文件](https://www.data.jma.go.jp/eqev/data/bulletin/hypo_e.html) · [格式和质量码](https://www.data.jma.go.jp/eqev/data/bulletin/data/format/hypfmt_e.html) |
| GeoNet | 45,426 | 3.0 | 取 GeoNet CSV 快照，明确 earthquake、manual、confirmed/reviewed/final，至少 5 台站、gap≤180°、RMS≤1 s。FDSN 与 CSV 的逐年差异见审计。[CSV 查询](https://quakesearch.geonet.org.nz/) · [字段说明](https://www.geonet.org.nz/data/types/eq_catalogue) |
| INGV | 44,161 | 2.5 | ISIDe 分窗下载并按事件 ID 对应首选 QuakeML 震源，取明确 earthquake 且首选震源 manual、reviewed/final。[ISIDe](https://data.ingv.it/en/dataset/09) · [事件接口](https://webservices.ingv.it/fdsnws/event/1/) |
| NCEDC | 28,813 | 2.5 | 公共云年度 CSV，按明确 eq/earthquake、至少 8 台站、gap≤180°、RMS≤0.5 s、水平误差≤2 km、深度误差≤5 km。原有状态码随记录保留。[年度归档](https://ncedc.org/db/cloud.html) |
| USGS Hawaii / Puerto Rico / Alaska | 14,366 / 2,659 / 15,841 | 2.5 / 2.5 / 3.0 | FDSN 按 `hv` / `pr` / `ak` 贡献者、区域、earthquake、reviewed 下载。夏威夷和波多黎各使用完整数值筛选，阿拉斯加主筛选为 RMS≤1 s、深度误差≤5 km，完整水平定位验证另列 `spatial_quality_verified`。[贡献者目录](https://earthquake.usgs.gov/data/comcat/catalog/) |
| SED Switzerland | 993 | 2.0 | 瑞士 SED QuakeML，首选震源及震级，明确自然地震，manual 和 confirmed/reviewed/final，加完整数值定位筛选。[SED 事件服务](https://www.seismo.ethz.ch/en/knowledge/earthquake-data-and-analysis-tools/fdsn-web-services/) |
| USGS PNW / Utah / New Madrid / Montana | 1,330 / 3,196 / 1,243 / 2,914 | 2.0 | USGS FDSN 的 `uw` / `uu` / `nm` / `mb`，按区域、earthquake、reviewed 下载并加完整数值定位筛选。保存实际首选机构及震级类型。[查询接口](https://earthquake.usgs.gov/fdsnws/event/1/) |
| NOA Greece | 13,145 | 2.5 | 2014–2025 年 144 个来源月均通过覆盖核验。2018–2025 年标准建模窗口使用首选震源、人工且 reviewed/confirmed/final 的地震、完整数值定位筛选。训练 / 验证 / 测试为 124 / 4,927 / 8,094。[NOA FDSN](https://eida.gein.noa.gr/fdsnws/event/1/) |
| NORWAY SW | 619 | 0.0 | 作者 HypoDD 相对重定位。按同包 Nordic 记录对照事件编号、时间和 ML。至少 8 个差分约束且对应差分 RMS≤0.5 s。差分质量指标按作者方法解释。[ISC 作者条目](https://doi.org/10.31905/C63YMAEK) |
| NORWAY Bitdalsvatn | 648 | 0.0 | 作者 QuakeML 的首选震源和震级，明确 earthquake、ML≥0、水平不确定度 (0,2] km、深度不确定度 (0,5] km。保留首选解的原始缺测字段。[ISC 作者条目](https://doi.org/10.31905/6V0YYDFA) |

完整数值筛选指至少 8 台站、gap≤180°、RMS≤1 s、报告水平误差≤2 km、深度误差≤5 km，NCEDC 的 RMS 使用表中更严格门槛。所有震级门槛均为当前固定研究选择。时变完备性需在对应训练期、地区和震级类型下估计。

首批 JMA、GeoNet、INGV、NCEDC 的默认验证与测试起点为 2014-01-01、2016-01-01，JMA 起止按档案 JST 年界换算。随后 USGS 和瑞士默认观测 2014–2025 年，验证与测试起点为 2019-01-01、2022-01-01。两个挪威目录使用各自观测期和切分。精确边界与实际计数见各批 `reports/summary.json` 和配置。跨区独立性需考虑瑞士/INGV、PNW/NCEDC、Utah/Montana 以及两个挪威目录中的候选同震。

## EarthquakeNPP 与项目历史输入

EarthquakeNPP 作者仓库固定到提交 `26d18048e1ca8ff2b02c7016b993de48ed0760f5`。下载原 CSV、作者说明和区域形状文件，记录 Git blob 与 SHA-256，按作者 UTC 日期协议和投影坐标生成各自缓存。源表缺少深度，序列保存时间、震级和二维位置。记录数包含历史上下文。[作者数据目录与切分协议](https://github.com/ss15859/EarthquakeNPP/blob/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Datasets/README.md)

| 基准 | 筛选下限 | 记录数 |
|---|---:|---:|
| `ENPP_ComCat25` | 2.5 | 92,263 |
| `ENPP_SCEDC20` / `ENPP_SCEDC25` / `ENPP_SCEDC30` | 2.0 / 2.5 / 3.0 | 130,352 / 43,584 / 12,988 |
| `ENPP_QTMSanJacinto10` / `ENPP_QTMSaltonSea10` | 1.0 | 21,291 / 45,570 |
| `ENPP_White06` | 0.6 | 58,636 |
| `ENPP_JapanDeprecated`，旧实验兼容 | 2.5 | 37,581 |

三档 SCEDC 是嵌套样本。旧 QTM 加载器的来源是 SCEDC 12 MAD 原始目录，与上表固定的作者基准快照分别管理。旧 White 适配器的文件 URL 可在 `src/catalogs/white.py` 查到。[SCEDC QTM](https://scedc.caltech.edu/eq-catalogs/qtm.html)

- **川滇历史实验。** 复用项目继承的 `data/ChuanDian/raw/chuandian_2021.csv`，同目录含 `chuandian_2021.dat`。当前可追溯的入口是这份冻结文件，原始发布下载地址待补。川滇与 SCEDC 对照按 M≥3，观测期 `[2000-01-01, 2021-05-24)`，验证与测试起点分别为 2015-01-01、2018-01-01。
- **SCEDC 历史目标实验。** 从 [SCEDC 年度目录](https://service.scedc.caltech.edu/ftp/catalogs/SCEC_DC/) 取得的 SCSN 数据另存为 `data/SCEDC/raw/scsn_eq_only_snapshot_20261102.csv`，实际目标构建校验输入哈希与 `ET=eq`，取 M≥2.5，观测期 `[1985-01-01, 2020-01-01)`，验证与测试起点分别为 2005-01-01、2014-01-01。两个历史目标的构建入口是 `scripts/data/prepare_chuandian_scedc_tpp.py`，冻结结果的清单是 `experiments/revision/multiregion_pretraining/reports/chuandian_scedc_tpp_20261105/data.json`。
- **Geysers 等继承的诱发地震实验。** 项目原始输入已在 `data/Geysers/raw/`，含地震目录、注入和产出表。实际处理入口为 `scripts/data/build_geysers_processed.py`，各注入场址与自然地震目录分开管理。继承文件的外部发布版本以原项目记录为准。

## 暂存与待核对

| 数据 | 已核查的状态 |
|---|---|
| IPOC-Deep | 2007–2023 原 CSV 已下载，约 227 万条。A/B 且 M≥2.3 的筛选快照 42,660 条，源时间字段的 UTC 偏移待确认。原件在 `data/IPOCDeep/raw/`。[GFZ DOI](https://doi.org/10.5880/fidgeo.2026.050) |
| 冰岛 ISOR Hengill | 人工参考目录已下载，严格质量筛选后 19 条，验证与测试窗样本量不足。[COSEISMIQ 目录](https://www.coseismiq.ethz.ch/en/dissemination/catalogs/) |
| Sørfjorden / Maule | Sørfjorden 1,833 条，源时区及质量定义待核。Maule 仅有定位字段，当前留作位置分析，震级待补。[Sørfjorden](https://doi.org/10.31905/JA89PW86) · [Maule](https://doi.org/10.31905/ODY1A8PS) |

## 处理流程与复现

1. 保存原始响应及来源 URL、版本或查询参数，记录哈希。ZIP 检查 CRC，作者仓库按提交与 blob 固定，接口分窗保留覆盖清单。遇到空窗口时区分真实零事件和服务失败。
2. 按源文件格式还原 UTC、经纬度、深度单位和原震级类型。保留物理时间、源事件 ID 和质量字段。CWA 与 Wu 源表缺少可复用的稳定 ID，用版本内文件年份和行号生成身份。
3. 按各来源的质量协议筛选，再按区域及观测窗口生成标准源表。评估同震候选和可能的数据泄漏。相同时间但物理字段有差异的事件可保留。
4. 以左闭右开的物理时间区间拆分训练、验证、测试。归一化及参考统计使用训练期，后续区间可携带历史上下文。缓存使用 float64 时间间隔，单位为天。同刻事件用受时间分辨率约束的模型时间展开，原始物理时间留在 Parquet。
5. 逐事件核对源表和缓存，检查计分 ID、时间、震级、坐标、深度与源文件哈希。用真实 `prepare_data_tpp` 和 DataLoader 验收。精确配置保存在各缓存的 `catalog_cfg.json` 与各批次 `configs/`。

| 批次 | 处理入口，位于 `scripts/data/` | 远端报告目录，位于 `experiments/revision/` |
|---|---|---|
| JMA / GeoNet / INGV / NCEDC | `expand_catalogs_20261105.py`、`prepare_external_standard.py` | `catalog_expansion_20261105/reports/`、`catalog_standardization_20261105/reports/` |
| USGS 与 SED 第一批 | `download_regional_catalogs.py`、`prepare_regional_standard.py` | `catalog_additions_20261105/reports/` |
| USGS 与 SED 后续批次、NOA 与冰岛 | `download_more_catalogs.py`、`download_new_madrid.py`、`prepare_more_standard.py`、`resume_noa_catalog.py` | `catalog_more_20261105/reports/`、`catalog_optimization_20261105/` |
| Montana、挪威与暂存研究档案 | `normalize_research_20261106.py`、`prepare_research_standard.py` | `catalog_research_20261106/reports/` |
| EarthquakeNPP 固定版 | `download_enpp_20261106.py`、`prepare_enpp_benchmarks.py` | `catalog_benchmarks_20261106/reports/` |
| 台湾与东安纳托利亚 | `normalize_source_expansion_20261106.py`、`prepare_source_expansion_20261106.py` | `catalog_source_expansion_20261106/reports/` |

在远端项目内加载已验证缓存

```bash
cd /root/autodl-tmp/em_eqf
source /root/autodl-tmp/venvs/em_eqf-cu128/env.sh
python -c 'from src.data import Catalog; c = Catalog.by_name("Taiwan_CWA-Standard")(); print(len(c.full_sequence), c.root_dir)'
```

从本轮保存的原件复现解析、标准化和验收

```bash
cd /root/autodl-tmp/em_eqf
source /root/autodl-tmp/venvs/em_eqf-cu128/env.sh
python scripts/data/normalize_source_expansion_20261106.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/data/prepare_source_expansion_20261106.py
```

本地工作区 `D:/Doc/ntpp_transfer` 中按批次保存报告。此前的便携包分别位于 `catalog_benchmarks_20261106/earthquakenpp_benchmarks_supplement_20261106.tar.gz` 和 `catalog_research_20261106/research_catalogs_supplement_20261106.tar.gz`。每个包附原始来源、缓存、配置和 SHA-256 清单。

## 2026-11-18：训练事件数大于 1500 的扩充进度

本批要求新增 5 个**不同地区、井不重叠**且有实测注水时间序列的目录。当前完成 **1/5**，尚缺 4 个；未把候选或同井不同实验计入完成数量。已有数据保留。

| 新增目录 | 配对事件 | 训练 / 验证 / 测试（M > Mc） | 训练 Mc | 注水观测 |
| --- | ---: | --- | ---: | ---: |
| Bedretto_VALTER | 29004 | 10950 / 1546 / 2632 | -4.15 | 25198 |

来源：[Rosskopf 等原始数据](https://doi.org/10.3929/ethz-b-000658218)、[Yu 作者公开归档 v1.0.0](https://doi.org/10.5281/zenodo.15670705)。使用 5400 m/s 速度模型的高质量 HypoDD 目录，震级保持 MwA；不混用其他定位版本。14 个实验共用 ST1 井，整体只计一个场地。原始数据许可为非商业使用，代码许可不能替代数据许可。

沿用 70%/15%/15% 事件顺序切分，边界取相邻事件时间中点，仅用训练前缀 MAXC（0.1 震级间距）估计 Mc，并保留 M > Mc。标准化流量为 m³/min，压力为 Pa。保留原始采样间隔、UTC 时钟及缺测；HDF 数值行号不当作时间，后期文件从实际 epoch-ns 时间列读取。重复注水时刻整组排除，缺压力字段保持缺失。

**观测不连续：** `Bedretto_VALTER_observation_windows.csv` 给出连续有效观测窗。训练或计算似然必须按这些窗设置观测边界，不得把跨实验及采样缺口视作“期间没有地震”，也不得在缺口补零。事件仅保留在相邻有效流量观测（间隔不超过 60 秒）之间的记录。因此这是配对观测目录，不是整个 2021–2023 年的连续监测目录。新数据尚未接入训练任务或启动实验。

重建：`python scripts/data/prepare_bedretto.py`（pandas、numpy、h5py）。项目环境复跑、来源 SHA-256、训练 Mc 与项目实现、切分计数、流量换算和观测窗覆盖均已核验。[配对与空间审计](data/Bedretto_VALTER/pairing_audit.json) 列明检查范围，未获地理字段的目录不声称已认证。

继续检索的候选不计数：Grimsel 已取得作者地震及注水 MAT，原文件时区未注明、坐标为局部坐标，待核验；Raton 已取得作者地震目录，但尚未取得可配对的注水原件；Oklahoma/Kansas 高分辨率目录的期刊附件暂无法下载。候选不能替代 4 个尚缺的合格目录。

## Grimsel ISC (2026-11-20)

Eleven injection experiments at one site. Use the native experiment clock and local coordinates. Paired events: 4968. Train-only MAXC: -5.35. Strict M > Mc train/validation/test: 2663/672/557. Use per-experiment observation windows for likelihood. Injection rates are in m3/min. Rebuild with python scripts/data/prepare_stimulation_mat.py Grimsel_ISC.

## 2026-11-20: five paired injection sites

Counts are after chronological 70/15/15 splitting, training-only MAXC (0.1 bins) and strict M > Mc. Bedretto is outside this batch.

| Directory | Paired | Mc | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Grimsel_ISC | 4968 | -5.35 | 2663 | 672 | 557 |
| Paralana | 4752 | 0.05 | 2582 | 565 | 661 |
| Musreau_Lake | 14295 | 0.25 | 5801 | 1102 | 1186 |
| MSEEL_MIP3H | 11836 | -2.25 | 5156 | 967 | 1439 |
| Rotokawa | 12262 | 0.45 | 4761 | 1154 | 1245 |

Grimsel and Paralana use the original shared experimental clock. Keep each experiment and its coverage windows separate. Musreau uses four wells with simultaneous daily volume reports and the study main-area bounds. MIP-3H uses contractor job time plus reported subsecond location time, the same stage, and continuous one-second clean-fluid-rate records. One MIP event timestamp tie and seven Rotokawa timestamp ties remain; retain original event IDs.

Rotokawa uses preferred ML and the three-well spatial bounds of Yu et al. The hourly mass-flow workbook (t/h) has no verified time zone. Event coverage uses the intersection under UTC, NZST and NZDT. Exact hourly flow assignment remains unverified. Preserve well-specific flow values and pressure gaps.

Rebuild with scripts/data/prepare_stimulation_mat.py (Grimsel_ISC or Paralana), scripts/data/prepare_musreau.py, and scripts/data/prepare_mseel_rotokawa.py (MSEEL_MIP3H or Rotokawa). Source links and checksums are beside each processed directory.

## Five regional wastewater injection catalogs

Chronological 70/15/15 event split. MAXC is estimated on the training prefix using 0.1 bins. Counts below retain M > Mc. Monthly totals become eligible as features only after the local month ends; regulator filing delays may be longer. Well coverage and time resolution differ from event-scale stimulation records.

| Dataset | Wells | Months | Paired events | Mc | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oklahoma_Lincoln | 83 | 72 | 12614 | 1.35 | 5683 | 1539 | 1636 |
| Oklahoma_Oklahoma | 24 | 72 | 19722 | 1.05 | 8548 | 2350 | 2466 |
| Oklahoma_Woodward | 11 | 72 | 7815 | 1.25 | 4071 | 904 | 866 |
| Raton_LasAnimas | 21 | 70 | 14712 | 0.05 | 7012 | 1432 | 1543 |
| Raton_Colfax | 7 | 70 | 51620 | -0.25 | 20372 | 4277 | 4538 |

The three Oklahoma counties share the Skoumal et al. template catalog and Oklahoma Corporation Commission filings. Only metered saltwater disposal filings are used. Events within 2 seconds and approximately 5 km of paired events in the nine previously registered Oklahoma counties were excluded. Rebuild with `python scripts/data/prepare_oklahoma_templates.py`.

The two Raton regions share the earthquake catalog and Hill et al. well histories. They are separate regional samples within one basin. A latitude buffer (36.98 to 37.02 degrees, endpoints retained on their respective sides) separates catalogs. The 21 verified northern wells and seven southern wells are disjoint. San Pablo 11-4 is excluded. Rates in m3/day are converted back to monthly totals using calendar days. Only August 2016 through May 2022 is used; later rows in the source are a constant-rate forecast. Rebuild with `python scripts/data/prepare_raton.py`.

## Additional paired regions (2026-11-20)

Counts use chronological 70/15/15 splits before thresholding and training-only MAXC (0.1 bins, M > Mc).

| Dataset | Paired | Mc | Train | Validation | Test | Independent water observations |
|---|---:|---:|---:|---:|---:|---|
| Oklahoma_EastCentral | 4462 | 1.25 | 2120 | 476 | 568 | 72 monthly totals, 238 wells |
| Oklahoma_WestCentral | 4913 | 1.45 | 2255 | 277 | 293 | 108 monthly totals, 244 wells |
| Ohio_Harrison | 6072 | -1.05 | 2663 | 789 | 719 | 12 water-job totals, 12 wells |
| HFTS1_Sugg | 93042 | -2.25 | 41528 | 10177 | 8425 | 28 water-phase tracer group volumes, 8 wells |
| HFTS2_Boxwood | 27134 | -2.15 | 8803 | 1518 | 1240 | 3 water-job totals, 3 wells |

Oklahoma uses OCC metered saltwater disposal filings in both regions. EastCentral groups Pottawatomie, Seminole and Okfuskee counties and uses the 2011-2016 Skoumal catalog. WestCentral uses the 2015-2023 OGS archive; its 11 counties are listed in sources.json. A valid local county-month report is required for pairing. These are regional activity catalogs; individual earthquake causes are not labeled. Rebuild using prepare_oklahoma_templates.py and prepare_oklahoma_westcentral.py in scripts/data.

Ohio_Harrison groups two nearby pads (Ryser and Hamilton) as one region. Keep the disclosed job windows separate across gaps. Water totals are per completed job. The event sources provide origin time and magnitude, with pad association but without individual epicenter coordinates. Rebuild with scripts/data/prepare_ohio_harrison.py.

HFTS1_Sugg uses final Sugg A-171 event solutions from Reagan County paired by treated well and stage. The CFT water-phase report gives volumes for groups of stages, each with a stimulation date. Processed timestamps apply a fixed two-local-calendar-day lag because some events in the assigned group cross midnight after that date; actual public filing delays can be longer. Temporal gaps between monitored stages have unknown exposure. Rebuild with scripts/data/prepare_hfts1_sugg.py.

HFTS2_Boxwood uses the final multi-well misfit-filtered Boxwood 1H, 2H and 4H catalogs in Loving County. Independent water measurements consist of three completed-job totals. Pump slurry and pressure readings are attached to individual detected events and are unsuitable as same-event predictors or as continuous water flow. FracFocus timestamps do not specify a timezone; events are kept only in the common job interval under UTC and local civil time. Date conversion does not establish actual filing time. Rebuild with scripts/data/prepare_hfts2_boxwood.py.

Both HFTS sites have distinct operators/locations and well identifiers. For transfer experiments, account for common monitoring or reporting sources across regions. Independent water resolution is much coarser than origin times in all five regions.
