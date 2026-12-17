# 盘中 KDJ 金叉监控

`src/services/intraday_kdj_watch.py` 在交易时段内轮询自选股（`STOCK_LIST`）与大盘指数（默认台股加权 `TWII`、费城半导体 `SOX`、纳斯达克 `IXIC`），当 KDJ 的 K 线上穿 D 线（黄金交叉）时发送邮件，并附上每个标的的贪婪指数与买卖分数（1-100）。

它是独立于告警中心（[alerts.md](alerts.md)）的轻量工具：告警中心的 `kdj_cross` 规则只评估**已收盘日线**，本工具专门评估**盘中未收盘 K 棒**。

## 运行

```bash
# 单次扫描（GitHub Actions / cron 使用）
python -m src.services.intraday_kdj_watch --once

# 本地常驻，每 5 分钟轮询
python -m src.services.intraday_kdj_watch --loop --poll-seconds 300

# 立即发送完整快照邮件（休市也执行），用于验证邮件配置
python -m src.services.intraday_kdj_watch --once --report --force

# 只打印不发信
python -m src.services.intraday_kdj_watch --once --report --force --dry-run
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--stocks` | `STOCK_LIST` | 逗号分隔；台股请写 `2330.TW` / 上柜 `6488.TWO` |
| `--indices` | `TWII,SOX,IXIC` | 支持 `TWII`、`SOX`、`IXIC` |
| `--intervals` | `1d,60m` | `1d`=含当日未收盘 K 棒的日线 KDJ；`60m`=60 分 K |
| `--poll-seconds` | `300` | `--loop` 轮询间隔（最少 60 秒） |
| `--state-file` | `data/intraday_kdj_state.json` | 已通知信号记录，同一根 K 棒只通知一次 |
| `--force` | 关 | 忽略交易时段过滤 |
| `--report` | 关 | 无金叉也发送快照 |
| `--dry-run` | 关 | 打印邮件内容，不发送 |

不新增环境变量：标的沿用 `STOCK_LIST`，邮件沿用 `EMAIL_SENDER` / `EMAIL_PASSWORD` / `EMAIL_RECEIVERS`。Gmail 需开启两步验证后使用「应用专用密码」作为 `EMAIL_PASSWORD`，SMTP（`smtp.gmail.com:587`）会自动识别。

行情来自 Yahoo Finance（yfinance），盘中数据通常有数分钟延迟。

## GitHub Actions

`.github/workflows/01-intraday-kdj-watch.yml` 在工作日每 10 分钟触发：UTC 01-05 时（台股盘中）与 UTC 13-21 时（美股盘中）。程序按标的所属市场过滤，非交易时段的标的不扫描。已通知的信号通过 `actions/cache` 跨次运行保存。

需要的 Secrets：`EMAIL_SENDER`、`EMAIL_PASSWORD`，可选 `EMAIL_RECEIVERS`；标的读取 `STOCK_LIST`（Variables 或 Secrets）。Fork 仓库需在 Actions 页面手动启用定时工作流。GitHub 定时任务在高峰期可能延迟数分钟到数十分钟，需要更及时的提醒请在本地或服务器使用 `--loop`。

手动触发（workflow_dispatch）可勾选 `report` 立即收到快照邮件，勾选 `force` 可在休市时测试。

## 指标口径

**KDJ**：台湾/中国惯用参数 (9,3,3)，`RSV = (C - L9) / (H9 - L9) × 100`，`K = 2/3·K₋₁ + 1/3·RSV`，`D = 2/3·D₋₁ + 1/3·K`，`J = 3K − 2D`，K、D 初值 50。黄金交叉定义为上一根 `K ≤ D` 且最新一根 `K > D`。邮件标注交叉位阶：K<20 低档交叉、K>80 高档交叉（留意钝化）。盘中 K 棒未收盘，收盘前信号可能反复。

**贪婪指数（1-100）**：以日线（含当日盘中 K 棒）计算，越高越贪婪。

| 成分 | 权重 | 含义 |
| --- | --- | --- |
| RSI14 | 20% | 动能 |
| KDJ-K | 15% | 9 日区间内相对位置 |
| MA20 乖离率百分位 | 20% | 当前乖离在近 250 日的分位 |
| 52 周区间位置 | 15% | `(C − 52W低) / (52W高 − 52W低)` |
| 波动率百分位（反向） | 15% | 20 日实现波动率越低越贪婪（对应 CNN Fear & Greed 的 VIX 成分） |
| 20 日上涨量能占比 | 15% | 上涨日成交量 / 总成交量 |

≤20 极度恐惧、21-40 恐惧、41-60 中性、61-80 贪婪、≥81 极度贪婪。

**买卖分数（1-100，越高越偏多）**：

- 趋势结构 40%：价格 > MA20、价格 > MA60、MA20 > MA60、MA60 较 10 日前上升，各 25 分。
- 逆向情绪 30%：`100 − 贪婪指数`。
- 短线时机 30%：基准 50；近 3 根日 K 出现 KDJ 金叉 +25（K<30 再 +10）、死叉 −25（K>70 再 −10）；J<0 +10、J>100 −10；MACD 柱体较前一日放大 +10，否则 −10。

≥80 强烈买进、65-79 偏多布局、46-64 中性观望、31-45 偏空减码、≤30 强烈卖出。设计思路为「顺势中找回调」：趋势向上但情绪不过热时分数最高。

这些分数是规则化启发式指标，权重未经回测校准，仅供研究参考，不构成投资建议。
