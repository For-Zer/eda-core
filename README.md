# eda-core

面向嘉立创EDA专业版（`lceda-pro` CLI 与 `.eprj3` 文件夹工程）的共享基础设施底座。

## 核心模块规划

| 模块 | 路径 | 职责 | 状态 |
| :--- | :--- | :--- | :--- |
| **CLI 封装** | `src/eda_core/cli/` | `lceda-pro` 进程探测、会话管理、返回值 `ok` 校验、异步写入落盘等待 | ✅ 已完成（4.1.126 实测） |
| **网表规范化** | `src/eda_core/netlist/models.py` | `PinRef` / `ComponentInfo` / `NetlistGraph` 标准化内表示与网络名规范化 | ✅ 已完成 |
| **网表解析** | `src/eda_core/netlist/parser.py` | `SCH_Netlist.getNetlist('JLCEDA')` JSON 解析 + `.eprj3` 无头导出 | ✅ 已完成（555 工程实测） |
| **网表比对引擎** | `src/eda_core/netlist/comparator.py` | 引脚–网络对连通性 Precision / Recall / F1、网络重命名无关等价、器件值与属性差异 | ✅ 已完成 |
| **几何引擎** | `src/eda_core/geometry/` | Gerber / 钻孔解析、`shapely` 几何与连通性运算、叠图核验渲染 | 🚧 规划中 |
| **多模型适配与评测** | `src/eda_core/eval/` | 统一多厂商大模型调用接口与可复现基准评测器 | 🚧 规划中 |

## 网表比对的关键语义

比对建立在**无序同网引脚对**集合之上：一个 `n` 引脚网络贡献 `n*(n-1)/2` 个引脚对。
因此 F1 衡量的是**纯电气连通性** —— 网络改名、用网络标签改写连线、学生采用等价修法，
只要最终落在同一导体上的引脚相同，F1 恒为 `1.0`。单引脚网络不产生引脚对
（孤立引脚在拓扑上就是孤立，与其标签无关）。

报告同时给出可解释的差异项：`missing_connections` / `extra_connections`（断线与短接）、
`component_diffs`（器件增删、阻容值、封装、LCSC 料号、引脚集、属性变化）。
`is_topologically_equivalent()` 只判断拓扑等价，忽略网络名与元件参数。

## 快速验证

```bash
# 单元测试（含真实 4.1.126 网表夹具）
python -m pytest -q

# 真实工程实测：无头打开 呼吸灯板-555.eprj3，导出网表并做自比对
python scripts/verify_netlist_555.py

# 重新采集真实网表夹具（只读打开，不改动用户工程）
python scripts/capture_netlist_555.py
```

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