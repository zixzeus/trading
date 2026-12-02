# 全市场商品期权「双层低估 + 动量共振」量化交易系统 (`options.quant_system`)

本模块实现了完整的商品期权买方量化研究、五维重复对比回测实验与 `TqSdk × ctpbee` 模拟/实盘双网关交易系统。

## 1. 核心特性

- **全市场动态选品（零固定白名单）**：自动扫描 `SHFE`、`INE`、`DCE`、`CZCE`、`GFEX` 五大交易所全部活跃商品期权品种，通过期权链总成交量/持仓量、单合约流动性、相对买卖价差及 `> 5 tick` 反彩票过滤门控动态筛选。
- **严谨美式/欧式定价与双层低估评分**：
  - 底层复用 `options.value_scanner_v2.scanner` 美式零漂移 CRR 二叉树与留一法 Huber 稳健二次微笑拟合，并配备向量化 2D CRR 树求解器加速数十万行历史回测；
  - 第 1 层：**品种级时序波动率风险溢价 (`IV_ATM / RV_20`) + 120日历史波动率锥分位 (`IV_Rank`)**；
  - 第 2 层：**行权价级微笑折价缺口 (`Smile_IV - IV`) + 25Delta 偏度优势 + 凸性/Theta 效率比**。
- **零未来函数全额权利金核算**：严格以信号次日开盘或次日盘中 `15m` K 线突破放量确认后的下一根 K 线成交，计入最小变动价位滑点与双边按手手续费，100% 全额权利金现金扣减与整手约束。
- **S0~S3 加仓/移仓与 E_Composite 五路复合退出状态机**：内置翻倍平半仓锁本、标的 ATR 吊灯移动止盈、IV 脉冲过热兑现、标的结构位止损、横盘时间止损与临近到期强平。
- **平台无关统一实时策略内核 (`strategy_engine.py`)**：采用端口-适配器（Ports & Adapters）架构，`RealtimeOptionStrategyEngine` 零依赖任何第三方交易平台包，统一接收标准化的 `QuoteTick` / `FillEvent` 并输出 `OrderIntent`；`TqSdk`（`TqKq` / `Paper`）与 `ctpbee`（`SimNow` / `Live`）均作为极薄 I/O 适配器壳共享同一套实时策略逻辑。
- **8 重盘前硬风控防火墙与双通道执行网关**：支持 `paper`（本地纸面账本）、`tqkq`（快期模拟盘）与 `ctpbee`（`simnow` / `simnow_7x24` 专属物理防实盘锁，以及未来双重安全锁保护下的 `live` 实盘限价报撤单）。

## 2. 常用命令

在仓库根目录执行（凭证自动通过 `utils.credentials` 从 `.env` 或环境变量加载）：

```bash
# 1. 运行完整单元测试套件
python3 -m unittest discover -s options/quant_system/tests -v

# 2. 一键构建 Parquet 数据湖、运行全部五轮对照回测实验并生成交互式 HTML 看板
python3 -m options.quant_system.live_runner --mode run-experiments

# 3. 盘后/盘前扫描五大交易所全市场最新低估期权观察池 (Watchlist)
python3 -m options.quant_system.live_runner --mode eod-scan

# 4. 验证 TqKq 模拟账户与 ctpbee SimNow 网关连通性
python3 -m options.quant_system.live_runner --mode sim-verify

# 5. 使用 SimNow 模拟账号在 ctpbee 上运行真实实时行情模拟交易（物理锁死禁止实盘 live，资金上限对齐 30万）
python3 -m options.quant_system.live_runner --mode simnow --ctp-env simnow

# 6. 或使用快期 TqKq 模拟盘监控
python3 -m options.quant_system.live_runner --mode monitor --gateway tqkq --max-cycles 10
```

