# 项目问题记录

记录可复现的环境、配置、依赖、代码和排错问题。待服务器验证的问题保存在 `inbox/`，确认后归入对应分类。

## 快速排错索引

| 错误关键词 | 记录 |
|---|---|
| `Checkpoint source hash differs from current implementation` | [Windows/Linux 历史检查点校验](01-environment.md) |
| `Full-catalog/aligned scoring differ` | [GPU 评分数值差异（待验证）](inbox/20261123-gpu-scoring-roundoff.md) |
| `Replayed MP2 differs from archive`、`Replay contract changed` | [冻结复算数值误差与合同恢复](05-methodology.md) |
| `Tensor-likes are not close`（冻结复算） | [运行时完整图浮点自检](05-methodology.md) |

## 分类

- [01 环境](01-environment.md)
- [02 配置启动](02-configuration.md)
- [03 中间件](03-middleware.md)
- [04 业务代码](04-business.md)
- [05 排错方法](05-methodology.md)
