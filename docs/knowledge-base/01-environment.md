# 环境问题

### [ENV-CKPT-001] Windows 历史 C0 检查点在 Linux 上源码校验失败

---
module: maed-v2-reference
category: 01
tags: [linux, windows, checkpoint, provenance]
difficulty: 3
status: 已解决
date: 2026-11-23
keywords: [Checkpoint source hash differs from current implementation]
---

#### 问题现象

学校 Linux 服务器部署 `397a0d0` 并校验输入包成功，19 项元路径测试通过；Eedi/MP0 的 `--stage prepare` 在读取历史 C0 时抛出 `ValueError: Checkpoint source hash differs from current implementation`，尚未启动正式训练。

#### 定位过程

- 2026-11-23：本地实际读取 Eedi C0，历史摘要和 Windows 工作树摘要均为 `105ad650956deff8a6cbe8c507a4bed5828d3ff28545946855cb19005c7a195b`。仅将 v2 摘要字典的相对路径键换成 POSIX 表示后，摘要为 `ad24df56c42e63fead33e0a5289d864a2d3c311d21acc52b43e4cd099b910e2e`，冻结校验函数复现同一异常。
- 2026-11-23：逐一对照 66 个冻结依赖源码文件与 `git show 397a0d0:<path>`：字节全部相同，均未包含 CRLF，排除版本及换行变化。
- 2026-11-23：先增加 8 项回归测试复现失败，再修改独立参照加载适配器。8 项回归测试通过；按 POSIX 源码摘要语义读取三数据集的真实 C0 均通过。
- 2026-11-23：完整元路径测试共 27 项通过；在 POSIX 源码摘要语义下运行 Eedi/MP0 的 CPU `prepare`，输出 `Meta-path input checks passed: Eedi/MP0 | device=cpu`。未启动正式训练。
- 2026-11-23：用户在学校服务器部署补丁后反馈：27 项元路径测试全部通过（6.856 秒），原始 CUDA 预检输出 `Meta-path input checks passed: Eedi/MP0 | device=cuda`，本问题确认解决。其他数据集的完整工程检查属于后续实验部署步骤。

#### 根本原因

冻结函数 `maed_v2.training.source_hash()` 对 v2 文件使用 `str(path.relative_to(ROOT))` 作为字典键，Windows 产生反斜杠，Linux 产生正斜杠；即使文件字节一致，整个摘要也不同。继承部分已经使用 `.as_posix()`，没有同类差异。

#### 解决方案

仅修改未冻结的 `scripts/run_graph_causal_debias.py` 参照适配层。用原始文件字节和原始继承摘要计算 POSIX、Windows 两种历史摘要；只有当前和归档摘要均属于这两个可证明等价的值时，才在独立函数命名空间中给原冻结校验函数提供已验证的历史摘要。冻结源码、模块全局变量、历史检查点及数据均不修改，原函数的契约、载荷、配置、状态和执行参数校验保留。

不要直接改冻结源码中的路径表达式、删除校验或重写历史检查点来掩盖错误，这些操作会改变实验来源。

#### 验证方法

- `python -m unittest discover -s tests -p 'test_metapath_reference_portability.py' -v`：验证跨平台等价加载，拒绝未知源码摘要、源码字节变化、数据变化、契约和载荷损坏，并确认归档及模块全局变量不被修改。
- 本地用真实数据和三份 C0 重放 POSIX 源码摘要语义：Eedi、algebra2005、XES3G5M-sub-small 全部通过。
- 部署补丁后，在 Linux 复跑元路径全套测试及 `python -u scripts/run_metapath.py --dataset Eedi --arm MP0 --stage prepare --device cuda --run-id metapath_school_seed2024_20261123`。

服务器验证已通过：`Ran 27 tests in 6.856s / OK`，随后 Eedi/MP0 的 CUDA `prepare` 成功；历史 C0 和冻结源码未修改。
