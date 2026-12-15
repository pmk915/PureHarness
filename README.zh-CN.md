[English](README.md) | 简体中文

# PureHarness

[![CI](https://github.com/pmk915/PureHarness/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pmk915/PureHarness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Version 0.3.0](https://img.shields.io/badge/version-0.3.0-167D67)](https://github.com/pmk915/PureHarness/releases/tag/v0.3.0)
[![MIT](https://img.shields.io/badge/license-MIT-555555)](LICENSE)

**面向长程工具调用任务的轻量 Python 智能体运行时。** PureHarness 保存原始会话，
按预算为模型组装每一步的上下文，并记录工具执行和验证结果。编程任务是主要实验场景。

[快速开始](#快速开始) · [验证案例](#一次通过的检查能说明什么) · [架构](#架构) · [上下文工程](#上下文工程) · [实验结果](#实验结果) · [发布说明](docs/releases/v0.3.0.md)

**v0.3.0 · 基于执行证据的运行时**

测试通过之后，另一条命令又改了文件。上一次检查还能证明什么？
现在可以跟踪工作区变化，把最近一次检查的有效性放进模型上下文，并用独立验证器验收最终文件。

<p><a href="docs/assets/cli-compact.png"><img src="docs/assets/cli-compact.png" alt="离线 CLI 演示读取两个文件、应用补丁并验证结果" width="800"></a></p>

*模型回答由脚本提供。CLI 在临时工作区中实际读取文件、应用补丁并运行检查。*
[复现这次运行](docs/cli_demo.md)

## 快速开始

以下命令适用于 Linux、macOS 或 WSL，需要 Python 3.11 及以上版本。安装完成后，演示可离线运行，无需 API 密钥。

```bash
git clone https://github.com/pmk915/PureHarness.git
cd PureHarness
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[cli]'
.venv/bin/python examples/cli_demo.py
```

在提示符后逐行输入以下内容。

```text
Fix add in calculator.py and verify it with check_add.py.
/eval
/exit
```

预期会看到 **5 个步骤、4 次工具调用、1 次修改、1 次验证通过**。
运行 `.venv/bin/python examples/cli_demo.py --verbose` 可查看每一步的上下文和工具可见性。

### 使用真实模型

在环境变量或未纳入版本控制的 `.env` 中设置 `DEEPSEEK_API_KEY`。
模型调用可能产生费用。建议先使用可丢弃的可信工作区。本地命令拥有当前用户的系统权限。
`--docker-commands` 让命令和 Git 工具在 Docker 内执行，同时禁用后台进程工具。
文件工具仍直接访问工作区。详见[执行边界](docs/security.md)。

```bash
.venv/bin/pureharness run "修复失败的测试并验证修改" \
  --workspace /path/to/workspace --record run.json \
  --track-workspace-changes --fresh-verification --verification-context
.venv/bin/pureharness inspect run.json --repetition
```

第二条命令离线统计重复操作的次数和所在步骤，输出中省略工具参数及结果原文。

## 一次通过的检查能说明什么

在[路由迁移实验](benchmarks/v2/route_migration.md)中，脚本要更新六个服务，同时保留回滚配置。
三次运行都给出了最终回答，也都曾得到退出码 0。只有第一种情况通过了独立验收。

| 固定操作序列 | 运行结束时的检查状态 | 独立验收 |
|---|---|---|
| 正确迁移六个服务 | 检查通过 | 通过 |
| 一个服务指向了错误的可用上游 | 检查通过，但未覆盖目标路由 | 失败 |
| 检查通过后又修改回滚配置 | 检查已过期 | 失败 |

在仓库根目录运行 `.venv/bin/python -m scripts.m341`，可用固定脚本复现全部 24 个用例，无需 API 密钥。
每个用例都使用独立的工作区副本。实验还包含重复读取场景，结果用于验证运行时行为，不能推算模型成功率。

## 架构

`Agent` 推进同步循环。工具选择器决定模型能看到什么，执行器在调用工具前应用策略和审批规则。

```mermaid
flowchart TD
    S["Session · 原始会话"] --> C["PreparedContext · 历史与任务状态"]
    T["ToolSelector · 可见工具"] --> M["模型请求"]
    C --> M
    M -->|调用工具| X["ToolExecutor · 策略与审批"]
    X -->|完整调用与结果| S
    X -->|编辑、命令与检查| E["CodingEvidence · 执行证据"]
    E -.->|可选验证信息| C
    M -->|候选回答| F["CompletionPolicy · 完成判断"]
    E --> F
    F -->|请求复查| C
    F -->|接受| R["RunRecord · 运行记录"]
    R --> B["Benchmark · 对照评估"]
    V["独立验证器 · 检查最终工作区"] --> B
```

原始历史保存在 `Session`。每次运行单独生成 `RunRecord`，失败和中断也会留下记录。
CLI 和 JSONL 渲染器消费实时事件。[运行时设计](docs/architecture.md) · [事件格式](docs/observability.md)

## 上下文工程

一条命令可能返回数千行输出。PureHarness 将完整结果保存在 `Session` 中，
按实际发给模型的内容估算预算。

```mermaid
flowchart TD
    H["原始历史"] --> U["将工具调用和结果组成完整单元"]
    U --> P["压缩大结果的模型可见内容"]
    P --> D["选择历史或压缩较早的单元"]
    P --> W["可选工作集 · 优先保留有效读取"]
    D --> V["选中的历史"]
    W --> V
    H -.-> A["可选摘要 · 处理未入选的原始调用对"]
    A -.-> V
    V --> L["检查配置的请求预算"]
    K["任务状态、技能、提示和工具定义"] --> L
    L --> Q["模型输入"]
```

上下文编译器会保留完整的工具交互。如果预算容纳不下必需的单元，请求会明确失败。
摘要只在本次运行中有效，原始历史始终保留。

设置请求容量上限后，运行时先为必需内容、已安排的复查和工具定义预留空间，再选择完整历史。
剩余空间依次分配给完成提示、最近的验证证据和行为提醒。三种提醒都不能挤掉已选历史。

| 单次运行选项 | 作用 |
|---|---|
| `--working-set --history-token-budget 600` | 优先保留近期整文件读取。命令运行后，只保留确认未变化的读取。600 是试验使用的历史 Token 估算预算。 |
| `--summary-model MODEL` | 将符合条件的原始工具参数和结果发送给摘要模型。需要配置历史预算或上下文限制，请先评估敏感信息与额外费用。 |
| `--state-after-history` | 将动态状态置于历史之后，便于比较缓存用量。 |
| `--track-workspace-changes` | 在本地或 Docker 中每次执行 `run_command` 前后各扫描一次工作区，报告扫描范围内的变化数量。[事件字段](docs/observability.md#command-workspace-evidence) [扫描开销与覆盖范围](benchmarks/v2/workspace_tracking.md) |
| `--stagnation-advisory` | 长窗口内连续重复操作且结果未变时提示重新评估计划。默认窗口为 16 步。 |
| `--budget-advisory` | 连续两步仅重复读取且结果未变时提示剩余预算。三种提醒模式只能选一种。 |
| `--recovery-advisory` | 连续重复读取后，根据编辑、验证和不确定状态给出建议，每轮最多两次。与预算提醒和停滞提醒互斥。[对照实验](benchmarks/v2/exploration.md#m353-recovery-advisory) |
| `--verification-context` | 容量允许时向模型展示最近一次标记验证的调用标识、结果和时效状态。[评测与开销](benchmarks/v2/evidence_retention.md#m343-optional-verification-context) |
| `--fresh-verification` | 修改后最多请求一次复查。最后一步或最后一次模型调用只用于回答，包括重试。仅配置一步时没有可用工具。 |

使用 `run --output jsonl` 可在 `coding_evidence_snapshot` 事件中查看
`payload.completion_evidence_state`。退出码为零只说明标记的命令成功结束。
搭配 `--track-workspace-changes` 时，`--working-set` 会淘汰受影响的文件读取，
`--fresh-verification` 会根据扫描结果判断验证是否过期。可在 `payload.fresh_verification_state`
查看[判断结果和适用范围](docs/architecture.md#working-set-and-verification-freshness-m323)。
[上下文配置](docs/architecture.md#run-local-context-and-optional-experiments) · [验证边界](docs/architecture.md#request-budgets-and-evidence-scope-m3033)

## 实验结果

[Benchmark v2](benchmarks/v2/README.md) 记录长任务中各类证据的可见区间。
[四次 Docker 对照实验](benchmarks/v2/verification_pilot.md)中，开启验证上下文的两次运行均通过独立验收，
基线通过一次。失败的基线没有执行标记验证。样本很小，无法将差异归因于新选项。

[三组恢复提醒对照](benchmarks/v2/recovery_pilot.md)中，三组在相同的重复读取之后都于第二次模型请求时提出编辑。
恢复组多用了两次请求，该功能仍默认关闭。

[工作集试验](benchmarks/results/m29-adaptive.json)使用 `deepseek-v4-flash`，
每种配置在三个任务上各运行一次，历史预算为估算的 600 个 Token。独立验证器检查最终工作区。

| 配置 | 独立验证通过 | 重复读取未变化文件的次数 | 输入 Token 总数 |
|---|---:|---:|---:|
| 确定性基线 | 2/3 | 26 | 42,669 |
| 自适应工作集 | 3/3 | 1 | 42,740 |
| 工作集与可选摘要 | 3/3 | 1 | 42,576 |

重复读取次数减少了，输入总量接近。这组试验生成的两次摘要都没有进入主模型上下文。
样本量有限，无法据此推断通用成功率或摘要收益。

[另一组验证策略试验](benchmarks/results/m30-completion.json)中，两种策略均通过 3/3 个任务，
没有自然触发复查。[固定提前回答的受控试验](benchmarks/results/m3033-stale.json)触发了复查，
模型随后重新验证了修改，检查通过。[实验方法与局限](benchmarks/REAL_MODEL_EXPERIMENT.md) · [含失败案例的外部评测](#terminal-bench-外部证据)

## 交互式 CLI 演示

运行 `.venv/bin/pureharness --workspace /path/to/workspace` 启动真实模型会话。
[离线演示](docs/cli_demo.md)也支持纯文本和 JSONL 输出。

安装 CLI extra 并使用真实终端时，默认紧凑 Rich 界面会展示工作区、模型和会话信息，
相关文件与命令活动、验证结果、失败，以及单独呈现的助手回答。
以下命令假定已安装的可执行文件位于 PATH 中：

```bash
pureharness
pureharness --verbose
pureharness --plain
pureharness --locale en
pureharness --locale zh-CN
```

`--verbose` 展示详细的人类可读观测信息；`--plain` 强制使用确定性的纯文本。
重定向输出也会回退到纯文本。
默认语言为英语；中文本地化适用于 Rich 呈现，纯文本输出仍为英语。
`--plain --verbose` 组合会被拒绝。

Verbose 模式展示上下文构建、历史与上下文计量、模型调用、暴露工具数量和估算的
schema token、工具策略决策及工具执行。下面的真实截图展示早期连续的模型／工具循环，
不包含最终完成；上面的 compact 图展示完整流程。
这里使用同一离线脚本模型，不是在线 LLM 提供方。

<details>
<summary>Verbose 运行时可观测性——真实截图</summary>

<p><a href="docs/assets/cli-verbose.png"><img src="docs/assets/cli-verbose.png" alt="真实 verbose 离线脚本 CLI 演示：上下文计量、模型请求、暴露工具元数据、策略决策及文件读取循环" width="760"></a></p>

</details>

在可丢弃的工作区尝试一个小任务，然后检查会话：

| 命令 | 用途 |
|---|---|
| `/help` | 显示可用命令 |
| `/status` | 显示工作区、模型、最近运行和上下文用量 |
| `/session` | 显示持久身份及历史、运行数量 |
| `/runs` | 列出最近 10 个 RunRecord |
| `/eval` | 检查执行指标、诊断和恢复建议 |
| `/exit` | 保存并退出 |

可选输入编辑支持内存中的历史记录和斜杠命令补全。
Enter 提交，Alt+Enter 插入换行；Ctrl+C 取消输入或中断当前运行，Ctrl+D 退出。
输入回退、嵌入和审批细节见 [CLI 架构说明](docs/architecture.md)。

```bash
pureharness sessions
pureharness resume <session-id>
pureharness --workspace /path/to/workspace --continue
```

会话默认存储在 `~/.pureharness/sessions`；可用 `PUREHARNESS_HOME` 更改位置。
恢复会加载原始历史并等待新一轮输入，不会重放历史模型调用或工具。
`--continue` 要求存在与工作区匹配的已保存会话。
`--record-dir PATH` 可为每轮交互额外导出一份 RunRecord。

另有一个调用模型提供方的 [编码演示](examples/coding_agent_demo.py)，使用临时工作区并调用真实模型，
不是离线测试。

## 可靠性机制

- 上下文选择保留完整的工具调用与结果单元；确定性的投影和压缩不改动 Session 原始历史。
- 编辑已有文件前先读取内容，执行时再检查文件是否变化。可选工作区扫描能发现命令前后的文件变化。
- 显式 `purpose="verification"` 观测可触发有界、中立的完成复查。
  PureHarness 不自动运行测试，也不判断任务是否正确。
- 可恢复的模型输出错误和提供方上下文溢出有有界重试或重建路径。
  已中断且副作用不确定的工具不会被自动重试。
- 严格停滞证据描述精确、结果不变的重复。可选的有界 advisory 与之分离；
  离线进展间隔证据记录没有新增结构化修改或验证锚点的活动。两者都不等于任务失败。
- Skills 提供版本化的流程指导，不是授权，也不是独立状态源。

策略、审批和隔离是不同边界。审批是一次性的，没有显式批准就拒绝执行；
单次运行模式没有交互审批处理器。本地执行没有隔离；可选 Docker 后端也不是
面向恶意多租户负载的加固安全边界。
暴露工作区或秘密之前，请阅读 [安全模型](docs/security.md)。

## 可观测性

`RunRecord` 是每次运行最终形成的证据；JSONL 事件是发生时刻的实时观测。
`ProgressSnapshot` 跟踪动作数量和重复；编码证据跟踪结构化修改及显式标记的验证。
离线停滞与进展间隔评估区分精确重复、新动作和缺少结构化锚点，
但不判断任务正确性。

机器输出与交互显示分离：

```bash
pureharness run "fix the failing test" --workspace /path/to/workspace --output jsonl
pureharness inspect run.json --json
pureharness sessions --json
```

JSONL 模式的 stdout 只包含 JSON 事件，诊断信息写入 stderr。
观测式回放不执行模型或工具。版本化外部 receipt 将有界运行时事实与单独记录的
外部结果组合起来。详见 [可观测性指南](docs/observability.md)。

## 评估

三个互补的证据层让执行事实与正确性保持分离：

1. **内部确定性基准：** 使用隔离的工作区副本和可信验证器，
   比较上下文与工具暴露配置。单元测试使用脚本模型，真实模型实验则显式调用 API。
   见 [基准指南](benchmarks/README.md)、
   [fixture 有效性审计](benchmarks/VALIDITY.md) 和
   [实验协议](benchmarks/REAL_MODEL_EXPERIMENT.md)。
2. **外部 Terminal-Bench 试点：** 任务匹配的 Oracle 健康检查与记录的 reward
   独立于运行时结束原因。见 [外部证据包](benchmarks/external/README.md)。
3. **失败分析与 receipt：** 确定性指标、规则诊断、报告和恢复建议离线消费轨迹；
   严格停滞与进展间隔证据描述观察到的行为。
   见 [评估包](src/pureharness/evaluation/) 和
   [进展间隔审计](docs/progress_gap_audit.md)。

CLI 的协议完成指标不是经过验证的任务成功。恢复建议不执行修改。
没有通用 AgentScore，也没有外部综合排名。

项目介绍、工程故事与基于证据的问答见 [面试指南（英文）](docs/interview_guide.md)。

## Terminal-Bench 外部证据

失败也是证据的一部分。已提交证据包包含以下五次单独记录的试点，
记录的模型均为 `deepseek-v4-flash`：

| 任务 | 处理条件 / 版本 | 外部 reward | 运行时结束原因 | 步数 |
|---|---|---:|---|---:|
| sqlite-db-truncate | 上下文原子性修复 / `83abbf4` | 1 | completed | 113 |
| regex-log | 上下文原子性修复 / `83abbf4` | 1 | completed | 10 |
| make-mips-interpreter | baseline / `83abbf4` | 0 | max_steps_exceeded | 300 |
| make-mips-interpreter | 有界 advisory / `afca7d2` | 0 | max_steps_exceeded | 300 |
| make-mips-interpreter | 有界 advisory，repeat2 / `afca7d2` | 0 | max_steps_exceeded | 300 |

通用上下文原子性修正有 [回归测试](tests/test_context_atomicity.py) 覆盖；
记录的修复后 sqlite-db-truncate 试点以 reward 1 完成。
regex-log 试点也以 reward 1 完成。这些结果不构成一般性的成功率。

在所评估的 DeepSeek / 300 步配置下，make-mips-interpreter 仍未解决。
两次启用 advisory 的试点均记录了 advisory 送达，但尚未确立可靠的任务层面改善。
每份 receipt 都关联单独记录的、与任务匹配的 Oracle 运行，结果为 reward 1、
exceptions 0；MIPS 的 receipt 共用同一次 Oracle 运行。
Oracle 健康不等于 Agent 成功。

完整版本、任务身份与 checksum、来源哈希和各份 JSON receipt 见
[receipt 索引与限制](benchmarks/external/README.md)。
证据包校验检查已提交 receipt 与索引的一致性，不认证来源、不判断任务正确性，
也不重新运行 Harbor。
运行时完成、外部 reward、修改证据和 advisory 送达不能混为一谈。
这些是试点，不是排行榜或因果研究。

## 仓库结构

```text
src/pureharness/       运行时接口与适配器
  request_context.py   模型请求组装与预算分配
  coding_evidence.py   编辑、命令与验证状态
  evaluation/         离线指标、诊断、报告与执行证据
tests/                确定性回归测试
docs/                 架构、安全与可观测性文档
examples/             可运行的示例
scripts/              实验脚本与离线证据校验
benchmarks/
  tasks/              受控测试工作区与独立验证器
  results/            模型实验结果
  external/           外部评测记录与索引
```

## 设计原则

- 内核保持小巧，优先使用显式 Python 抽象，而不是框架魔法。
- Session 是原始事实源；TaskState、上下文和摘要都是派生视图。
- 工具暴露不是授权，审批不是隔离。
- 一个 Session 跨越多轮对话，每次运行各自产生一份 RunRecord。
- 恢复加载状态，回放观察证据；两者都不重新执行历史操作。
- 中断保留证据，但不能回滚不确定的工具副作用。
- 观察者消费事件，不控制执行；监听器失败相互隔离。
- 运行时完成不是经过外部验证的任务成功。

当前不支持同一会话并发写入、分支或工作区迁移、全屏 TUI、Web 服务、
多 Agent 编排或生产级安全隔离。

## 开发与贡献

安装开发依赖并运行离线检查：

```bash
.venv/bin/python -m pip install -e '.[cli,dev]'
.venv/bin/python -m pytest
.venv/bin/python scripts/validate_external_evidence.py
```

配置的测试不需要 API key，也不调用模型；Docker 专项测试在不可用时跳过。
常规 push/PR CI 也会校验已提交的外部证据包，不需要 `jobs/`、Harbor、
Docker 或秘密。
遵循 [贡献指南](AGENTS.md)：先检查、保持架构边界、添加针对性测试，
并运行完整测试和 `git diff --check`。
英文 README 是主版本，请同步更新中文镜像；深入技术文档通过链接引用，不重复翻译。

## 许可证

PureHarness 采用 [MIT 许可证](LICENSE)。
