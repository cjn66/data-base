# C 角色工作台：先验收，再建模

你的最小交付物不是一堆原始栅格，而是一张合并主表：**一行 = 一个城市、一个日期、一个 500m 网格**。

## 请 A 按这个模板交付

必填列：

|标准列|含义|单位/范围|
|---|---|---|
|`city`|城市名称|文本|
|`date`|观测/影像日期|YYYY-MM-DD|
|`grid_id`|500m 网格唯一 ID|同一城市日期不可重复|
|`lst_c`|地表温度|℃|
|`ndvi`|NDVI|[-1, 1]|
|`green_share`|绿地占比|[0, 1]|
|`population`|网格人口数|非负|
|`pop_density`|人口密度|人/km²，500m 网格通常约为人口数 ÷ 0.25|

建议再给：`built_share`、`air_temp_c`、`humidity_pct`、`wind_ms`。脚本也能识别对应中文表头。

## 第一步：数据验收

```powershell
python urban_heat_modeling/validate_and_model.py --input "A交付的合并主表.xlsx" --sheet "合并数据"
```

先打开 `urban_heat_modeling/output/data_quality_report.md`。只要看到“阻断”，就把报告发给 A 修数据，**不要跑模型，更不要写结论**。

## 第二步：建模

验收通过后再运行：

```powershell
python urban_heat_modeling/validate_and_model.py --input "A交付的合并主表.xlsx" --sheet "合并数据" --run-models
```

会得到：

- `model_summary.md`：标准化回归系数、随机森林表现、跨城市验证。
- `cluster_profiles.csv`：四类区域的均值画像，供你命名“高温高人口低绿地”等类型。
- `figures/feature_importance.png`：特征预测贡献图。
- `figures/green_share_vs_lst_by_cluster.png`：绿地与温度的分群关系图。

## 你在答辩中必须能讲清

1. 为什么一行是“城市—日期—500m 网格”；因为所有变量在同一空间和时间单元内才可比较。
2. 为什么先验收；错位、重复、百分比单位错都会制造假的模型结果。
3. 为什么用留一城市验证；不能让同一个城市的相邻网格同时出现在训练和测试中，否则成绩会虚高。
4. 模型证明什么；它说明关联和预测贡献，不单独证明因果。
