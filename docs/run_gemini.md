# Gemini 3.8 Flash 实验运行说明

用 Gemini 3.8 Flash 作 actor，在 HotpotQA、LoCoMo、MuSiQue、PhantomWiki 上各跑一次 GRSE 和
MASkills。critic 和 optimizer 仍是本地的 Qwen3.8-27B。脚本是 `scripts/run_gemini.sh`。

训练和主实验（`scripts/run_main.sh`）一致：每个方法训练 5 轮，每轮用 validation 集决定是否保留
技能修改，得到最终技能库。区别只在测试：Gemini 按 token 计费，所以每个方法只跑一次，每个技能库只在
测试集上测一次（不做每轮的测试记录；PhantomWiki 的最终库测 1 遍而不是 3 遍）。详见脚本开头的注释。

## 0. 需要的环境

- 一台能跑 vLLM 的 GPU 机器：两张 48GB 的卡（如 A6000），或一张 80GB 的卡（A100/H100）。
- Python 3.10 以上。
- Google AI Studio 的 Gemini API key（需要付费层，免费层的请求限额不够）。

## 1. 安装

```bash
git clone https://github.com/yananma1029/GRSE-Skills && cd GRSE-Skills
pip install -e ".[language,analysis]"
pip install vllm
```

## 2. 下载数据

在 repo 根目录运行：

```bash
python scripts/fetch_hotpotqa.py
git clone https://github.com/snap-research/locomo env/locomo
python scripts/prepare_musique.py
python scripts/prepare_phantomwiki.py
```

## 3. 启动 Qwen3.8 服务

在 tmux 或另一个终端里一直开着，整个实验期间都要用：

```bash
vllm serve Qwen/Qwen3.8-27B --port 18001 --tensor-parallel-size 2 --max-model-len 65536 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
# 只有一张 80GB 卡时改成 --tensor-parallel-size 1
```

等服务启动完成再继续。服务不在本机或端口不同时，设置
`export QWEN_URL=http://<host>:<port>/v1`。

## 4. 设置 key，先做一次小测试

每个数据集训练 1 轮、只用几道题，花费几美分：

```bash
export GEMINI_API_KEY=...     # 只放在环境变量里，不要写进任何文件
bash scripts/run_gemini.sh --smoke
```

屏幕上每一步都应显示 `done (exit 0 ...)`，日志在 `logs/` 下文件名带 `_smoke` 的文件里。
有报错先不要开始正式实验，把 `logs/` 发给我们。

## 5. 正式实验

时间较长，建议在 tmux 里跑。按下面的顺序一个一个跑：

```bash
bash scripts/run_gemini.sh --bench hotpotqa    > gemini_hotpotqa.out 2>&1
bash scripts/run_gemini.sh --bench locomo      > gemini_locomo.out 2>&1
bash scripts/run_gemini.sh --bench musique     > gemini_musique.out 2>&1
bash scripts/run_gemini.sh --bench phantomwiki > gemini_phantomwiki.out 2>&1
```

**每跑完一个数据集，去 AI Studio 看一下累计花费**（见第 6 节），再决定是否继续。

某一步中途失败时，只重跑那一部分，例如 LoCoMo 只重跑第 3、4 类，或只重跑 MASkills：

```bash
bash scripts/run_gemini.sh --bench locomo --cats "3 4"
bash scripts/run_gemini.sh --bench musique --methods maskills
```

Gemini 高峰期偶尔返回 503，脚本会自动重试，不需要处理。

## 6. 费用估算

单位美元，按 2026 年 12 月 31 日前的价格（输入 $0.75、输出 $3.75 每百万 token）：

| 顺序 | 数据集 | 预计花费 | 累计 |
|---|---|---|---|
| 1 | HotpotQA | 约 15–25 | 约 15–25 |
| 2 | LoCoMo（4 类） | 约 65–90 | 约 80–115 |
| 3 | MuSiQue | 约 30–40 | 约 110–155 |
| 4 | PhantomWiki | 约 50–75 | 约 160–230 |

- **从 2027 年 1 月 1 日起价格翻倍**，尽量在 12 月 31 日前跑完。
- 学到的技能会让提示变长，实际花费可能偏向区间上限。花费接近预算时请停下，跑完的数据集结果一样有用。

## 7. 结果

- HotpotQA / MuSiQue：`experiments/eval/<数据集>_test500_<方法>_gemini_s42.json`（GRSE 的文件里也有空技能库的分数）
- LoCoMo：每个运行目录里的 `metrics/`（GRSE 第 0 轮 = 空技能库，最后一轮 = 最终技能库）
- PhantomWiki：`experiments/eval/phantomwiki_test_<方法>_gemini_s42.json`

把全部结果打包发给我们，包括轨迹（每道题各 agent 的输入输出）、critic 的 credit 和失败分析、每一轮的技能库，
后续分析学到的技能和案例要用。不包含数据：

```bash
tar czf gemini_results.tgz gemini_*.out logs experiments configs/runtime
```

压缩包可能有几个 GB。发送前确认里面没有 key（应输出 `key not found`）：

```bash
zcat gemini_results.tgz | grep -qaF "$GEMINI_API_KEY" && echo "key found, do not send" || echo "key not found"
```
