# eda-core

面向嘉立创EDA专业版（`lceda-pro` CLI 与 `.eprj3` 文件夹工程）的共享基础设施底座。

## 核心模块规划

| 模块 | 路径 | 职责 | 状态 |
| :--- | :--- | :--- | :--- |
| **CLI 封装** | `src/eda_core/cli/` | `lceda-pro` 进程探测、会话管理、返回值 `ok` 校验、异步写入落盘等待 | ✅ 已完成（4.1.126 实测） |
| **网表规范化** | `src/eda_core/netlist/models.py` | `PinRef` / `ComponentInfo` / `NetlistGraph` 标准化内表示与网络名规范化 | ✅ 已完成 |
| **网表解析** | `src/eda_core/netlist/parser.py` | `SCH_Netlist.getNetlist('JLCEDA')` JSON 解析 + `.eprj3` 无头导出 | ✅ 已完成（555 工程实测） |
| **网表比对引擎** | `src/eda_core/netlist/comparator.py` | 引脚–网络对连通性 Precision / Recall / F1、网络重命名无关等价、器件值与属性差异 | ✅ 已完成 |
| **几何引擎 — 解析** | `src/eda_core/geometry/gerber_parser.py` | RS-274X Gerber（`FS`/`MO`/`AD`/`AM` 宏、`D01-D03`、`G01-G03` 圆弧、`G36/G37` 填充区）与 Excellon 钻孔（`G85` 槽）解析为 mm 制 `shapely` 几何 | ✅ 已完成（555 全 12 文件实测） |
| **几何引擎 — 连通** | `src/eda_core/geometry/connectivity.py` | `STRtree` 空间索引 + 并查集，同层铜皮相交合并，电镀孔打通顶底层，输出物理铜皮网络 | ✅ 已完成（555 实测 77 网络） |
| **几何引擎 — 叠图** | `src/eda_core/geometry/overlay.py` | 主板 + 面板叠图 PNG 渲染、孔心最大偏差测量、配对/漏配开孔报告 | ✅ 已完成（孔心误差 0.000000 mm） |
| **几何引擎 — DFM** | `src/eda_core/geometry/dfm.py` | 铣刀最小槽宽（法向射线实测）、内角圆角半径（圆弧拟合）、相邻开孔 FR4 隔筋与开孔到板边间距校验 | ✅ 已完成 |
| **多模型适配** | `src/eda_core/eval/llm_client.py` | OpenAI 兼容多厂商客户端（同步/异步）、JSON/YAML 多模型配置、环境变量取 Key、schema 校验 | ✅ 已完成 |
| **基准评测** | `src/eda_core/eval/runner.py` | `BenchmarkRunner`：多模型 × 多样例 × 评分函数，输出可复现 JSON + Markdown 对比表，单模型失败不影响整轮 | ✅ 已完成 |

## 网表比对的关键语义

比对建立在**无序同网引脚对**集合之上：一个 `n` 引脚网络贡献 `n*(n-1)/2` 个引脚对。
因此 F1 衡量的是**纯电气连通性** —— 网络改名、用网络标签改写连线、学生采用等价修法，
只要最终落在同一导体上的引脚相同，F1 恒为 `1.0`。单引脚网络不产生引脚对
（孤立引脚在拓扑上就是孤立，与其标签无关）。

报告同时给出可解释的差异项：`missing_connections` / `extra_connections`（断线与短接）、
`component_diffs`（器件增删、阻容值、封装、LCSC 料号、引脚集、属性变化）。
`is_topologically_equivalent()` 只判断拓扑等价，忽略网络名与元件参数。

## 几何引擎的关键语义

Gerber 一律换算为 **mm 制 `shapely` 几何**，下游无需了解 Gerber 约定：

* **外框取中心线**：板框是以描边画出的闭合路径，取描边并集会让每边外扩半个线宽
  （JLCEDA 0.2 mm 外框就是 ±0.1 mm 误差）。`centerline_outline()` 追踪中心线，
  555 板实测外框 `(0, 0) - (100, 64)` mm，精度优于 0.02 mm。
* **跨层只认电镀孔**：顶层与底层铜在同一 XY 投影上重叠并不导电，中间隔着基材。
  只有**电镀孔**（通孔/过孔）能打通顶底层；非电镀孔（安装孔）绝不连通任何铜皮。
* **槽宽用边界法向射线实测**：沿开孔边界逐点向内侧投射法线，取最短穿出弦长 ——
  这正是铣刀需要穿过的壁到壁距离，对圆孔得直径、对槽得槽宽、对 L 形得最窄腿。
* **内角圆角用圆弧游程拟合**：端点为短弦（离散弧）的凸角通过三点外接圆还原半径；
  两条真实长边直接相交则是尖角，半径记 0 —— 圆铣刀无法加工。
* **测量公差 0.005 mm**：曲线边界以多边形离散到达，实测宽度总是略小于真实尺寸，
  判据不能因此误杀恰好达标的特征。
* **隔筋与板边留料也要查**：两个开孔之间留下的 FR4 筋，比铣刀直径还窄时一定会断 ——
  面板要上铜柱、要被手拿，断筋等于报废。`bridge_gap()` 量两孔边界最短距离：
  `< 0.8 mm` 报 `error / thin_cutout_bridge`，`[0.8, 1.2) mm` 报
  `warning / narrow_cutout_bridge`（能铣但脆），`≥ 1.2 mm` 通过。两孔**相切或重叠**
  时没有筋可言，报 `warning / merged_cutouts` 而不是“薄筋” —— 那是设计上合并成一个槽，
  把两者混为一谈会让人去找根本不存在的材料。`edge_gap()` 量开孔到外框的留料：
  面板外框是**包含**开孔的，所以判据是包含关系而非相交；`< 0.8 mm` 报
  `error / thin_edge_bridge`，开孔破出外框报 `error / cutout_breaches_edge`。
* **DFM 验收看 error 不看 warning**：warning 是给设计者的信息，error 才是被板厂退单的
  特征，因此调用方的验收谓词是 `dfm_ok = 没有 severity == "error" 的条目`。
* **中文字体回退**：标题与标注常含中文（工程名、面板名），而 Matplotlib 默认的
  DejaVu Sans 没有 CJK 字形，中文会渲染成方框并逐字告警。`configure_cjk_fonts()`
  安装 `Microsoft YaHei → SimHei → 常见 CJK → DejaVu Sans` 的回退链（只保留本机真实
  装有的字体），并关闭 `axes.unicode_minus` —— 否则负号 U+2212 在 CJK 主字体下同样
  缺字形。回退链在进程内生效，若被外部改写会自动重新安装。

## 多模型评测层的约定

* **API Key 只从环境变量取**：配置里只写 `api_key_env`（变量名），绝不写 Key 本身。
  `ModelConfig` 会校验该值必须是合法变量名，配置里出现 `api_key`/`key`/`token`
  字面量直接报错 —— 防止把密钥误提交进仓库。
* **一个客户端打通多家厂商**：DeepSeek / Qwen / OpenAI / Gemini 兼容网关 / OpenRouter /
  vLLM / Ollama 都提供 OpenAI 兼容的 `/chat/completions`，用 `base_url` 区分即可。
* **结构化输出**：`response_schema` 会自动追加 JSON 指令并按 JSON Schema 子集校验
  （`type` / `required` / `properties` / `items` / `enum` / `additionalProperties`），
  容忍模型输出里的 markdown 围栏与前后废话。
* **失败隔离**：一家厂商超时/500/返回空内容，只把该样例记为失败并附错误类型，
  整轮评测与其他模型照常跑完并出报告。
* **报告可复现**：JSON 记录每个样例的分数、指标、耗时、Token 与模型配置指纹
  （不含密钥）；Markdown 给出厂商/模型/版本/通过率/核心指标/耗时/Token 对比表。

## 快速验证

```bash
# 单元测试（含真实 4.1.126 网表与 Gerber 夹具、离线评测夹具）
python -m pytest -q

# 真实工程实测：无头打开 呼吸灯板-555.eprj3，导出网表并做自比对
python scripts/verify_netlist_555.py

# 真实生产包实测：解析 12 个 Gerber/钻孔文件、铜皮连通、叠图与面板 DFM
python scripts/verify_geometry_555.py

# 离线评测演示（脚本化适配器 + 真实连通性 F1 评分；不出网、不需要 Key）
python scripts/verify_eval_demo.py
python scripts/verify_eval_demo.py --print-config   # 真实多厂商配置模板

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