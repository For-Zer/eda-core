# eda-core

面向嘉立创EDA专业版（`lceda-pro` CLI 与 `.eprj3` 文件夹工程）的共享基础设施底座。

## 核心模块规划

| 模块 | 路径 | 职责 |
| :--- | :--- | :--- |
| **CLI 封装** | `src/eda_core/cli/` | `lceda-pro` 进程探测、会话管理、返回值 `ok` 校验、异步写入落盘等待 |
| **网表与工程规范化** | `src/eda_core/netlist/` | `.eprj3` 工程与网表读取，统一为标准化的器件、引脚、网络内部表示 |
| **网表比对引擎** | `src/eda_core/netlist/` | 引脚–网络对精确比对（Precision / Recall / F1）与图同构等价校验 |
| **几何引擎** | `src/eda_core/geometry/` | Gerber / 钻孔解析、`shapely` 几何与连通性运算、叠图核验渲染 |
| **多模型适配与评测** | `src/eda_core/eval/` | 统一多厂商大模型调用接口与标准答案测试器（输出可复现运行记录） |

## 集成方式

下游项目可通过 `git subtree` 完整引入并保留提交历史：

```bash
git subtree add --prefix=core https://github.com/For-Zer/eda-core.git main
```

## 开发环境要求

- Python ≥ 3.11
- 嘉立创EDA专业版桌面客户端（≥ 4.1.70，内置 `lceda-pro` CLI）

## 开源协议

MIT License
