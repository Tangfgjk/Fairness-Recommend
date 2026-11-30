### [ENV-NUMERIC-002] 服务器工程检查的两种评分路径存在小幅差异

---
module: metapath-engineering
category: 01
tags: [cuda, precision, conve]
difficulty: 3
status: 待验证
date: 2026-11-23
keywords: [Full-catalog/aligned scoring differ]
---

#### 问题现象

学校 RTX 4090 上，Eedi 三个模型的输入预检均成功；MP2 的真实数据单批更新及导出执行后，额外工程检查报告 `Full-catalog/aligned scoring differ: 0.0006201267242431641`，超过脚本仅使用的绝对阈值 `1e-4`。

#### 定位过程

- 两条路径分别进行单用户全候选矩阵评分与重复用户批量 ConvE/逐项点积；工程脚本还重复编码查询图。
- 本地 PyTorch 2.8.0+cu128、RTX 5060 Laptop 同一工程检查通过；服务器是 PyTorch 2.9.0+cu128、RTX 4090，尚不能归因于唯一因素。
- PyTorch 数值精度文档说明，数学等价的不同批量和切片计算并不保证数值完全相同，TF32 及不同运算顺序可能带来差异。
- 用户明确当前目标为在服务器运行代码。核对直接训练入口后，确认其不调用这一额外一致性断言；未修改模型、精度设置或阈值。

#### 根本原因

尚未在服务器完成受控精度对照。当前证据符合不同评分批量、GPU 内核或图重算引起的浮点差异，不能据此宣布模型逻辑错误或断言排序不受影响。

#### 解决方案

本次部署使用 `scripts/run_metapath.py --stage run` 直接执行正式实验，并通过 `scripts/report_metapath.py` 汇总。该入口保留已有输入、历史参照、来源合同、断点及结果完整性校验；不执行额外工程脚本中的批量评分绝对误差断言。使用独立正式 run ID，保留原工程预检记录。

#### 验证方法

后台日志应出现正式 epoch 进度，逐组完成时输出 `Completed:`。数值差异本身仍待后续受控检查；不把直接训练完成当作这一数值问题已被单独定位的证据。
