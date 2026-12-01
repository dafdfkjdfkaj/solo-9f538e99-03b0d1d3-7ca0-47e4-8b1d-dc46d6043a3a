# 训练批次加载服务（Training Batch Loader）

图像训练在检查点写完前中断后，续训必须拿回**同一批增强图**。本服务用
FastAPI + Pillow 提供确定性的批次加载：训练端提交随机种子和批大小，服务
按种子打乱图序并随机裁切；批次按批号确认，确认状态写入 SQLite，重启后从
首个未确认批继续，且重取的图序、裁切坐标和图像字节完全一致。

## 目录结构

```
.
├── app/
│   ├── batching.py      # 确定性引擎：种子→图序/裁切框/PNG 字节（纯函数）
│   ├── db.py            # SQLite 进度存储（WAL，确认事务）
│   ├── prefetch.py      # 2 线程池 + 每会话两槽预取 + 顺序交付门
│   └── main.py          # FastAPI 路由（/docs 可直接试）
├── samples/             # 固定样例图（10 张，确定性生成，尺寸 256~512）
├── scripts/
│   ├── generate_samples.py  # 重新生成样例图（带种子，可复现）
│   └── smoke_e2e.py         # 真实 uvicorn 进程的端到端冒烟
├── tests/               # pytest：引擎、管理器、HTTP 层共 13 项
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开交互文档并在页面上直接发请求：
#   http://localhost:8000/docs
```

不使用 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
IMAGE_DIR=./samples DB_PATH=./data/progress.db \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API（均在 /docs 可见可试）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/sessions` | 提交 `{"seed": 42, "batch_size": 3}`，返回会话（同参数幂等，返回同一 `session_id`） |
| GET  | `/sessions` | 列出所有会话及进度 |
| GET  | `/sessions/{id}` | 会话详情（`next_batch` 即首个未确认批） |
| GET  | `/sessions/{id}/batches/next` | 取当前批（阻塞到备好；后批先备好也不提前交付） |
| POST | `/sessions/{id}/confirm` | 检查点写完后确认 `{"batch_idx": n}` |
| GET  | `/sessions/{id}/debug` | 查看两个工作槽的 queued/running/ready/error 状态 |
| GET  | `/health` | 存活探针（Compose/容器 HEALTHCHECK 用） |

批次响应中每张图给出文件名、原图尺寸、裁切左上角、224×224 PNG 的
base64 字节与 sha256，批次另有汇总 `batch_sha256`，方便训练端比对。

### 确认语义（不可跳批）

* 只允许确认 `next_batch` 指向的批号；确认未来批号返回 `409 gap`，游标不动。
* 重复确认已确认批号返回 `409 duplicate`，游标保持不变——**重复确认不会跳批**。
* 全部批确认后再取批返回 `409`。

### 坏图处理

* 批次内任何图像无法解码（或短于 224px），返回 `422`，`bad_images` 列出
  全部问题文件名（basename），**游标不推进、不返回半成品**。
* 修好文件后再次调用 `.../batches/next` 即重试同一批（构建任务自动重新入队）。
* 注意：会话基于建会话时的图像清单（文件名+大小的哈希）。中途增删文件会
  改变清单，修复坏图请**原地替换同名文件**；需要换数据集时请新建会话。

## 确定性是怎么保证的

1. 文件名按字典序排序，消除目录读取顺序的不确定性；
2. 打乱顺序 = `random.Random(seed).shuffle(indices)`，只依赖种子与文件数；
3. 每张图的裁切流独立派生：`Random("crop:{seed}:{batch_idx}:{index}")`，
   其他批次增删不影响本批裁切框；
4. Pillow 固定 `convert("RGB")`、固定 224×224、固定 PNG 保存参数
   （`compress_level=6`），输出字节跨进程/重启一致；
5. 增强字节不入库，SQLite 只存会话与确认状态，重启后按同样参数重建即得
   同样字节。测试已对“重启前后逐字节 sha256 一致”做了实测。

## 并发模型（2 线程 + 预取 + 顺序门）

* 进程级 `ThreadPoolExecutor(max_workers=2)`，全局限流，任何时刻最多两个
  批次在构建。
* 每个会话最多占两个槽：当前批 `next_batch` 与紧接的 `next_batch+1`，
  建会话/确认后立即补槽，两个线程可同时准备当前批和后批。
* **交付门**：取批接口只交付 `next_batch` 对应 future；后批即使先 ready
  也留在槽里等待，当前批确认、游标前进后才会被交付。
* 构建失败的 future 会被摘除并在下次请求时重新提交（同一确定性批次）。

### 取批与确认重叠（竞态修复）

取批（GET）和确认（POST）会在同一会话上并发。实现保证：

* **确认回包即真相**：确认回包的 `next_batch` 直接来自 SQLite 提交结果；
  内存游标在**产生回包之前**按每个确认结果同步（包括 `duplicate`/`gap`，
  它们的回包同样携带已提交的游标）。因此回包显示进度已推进后，**新
  发出的取批**一定按首个未确认批作答。
* **单代快照**：取批在会话锁内一次性捕获 `(next_batch, future)`，
  然后在**不持锁**的情况下等待构建完成（长时间裁切不会拖住同一会话
  的确认）；完成后重新比对游标：
  * 游标未变 → 返回该批，且 `batch_idx`、`next_batch`、图像都来自同一
    次快照（即“按确认前进度作答”）；
  * 游标已推进 → 旧图配新游标会混代，改为继续等待新的首个未确认批
    （若该确认已到末批，则返回 409）。
* **末批交错**：在途取批遇到末批确认，只能拿到**完整的末批**（携带确认
  前的游标）或 **409**，不再出现 `KeyError`→500；末批确认完成后的**新**
  取批恒为 409。
* 会话锁只在读写槽位/游标时短暂持有，不是等待构建用的锁，因此两个
  工作线程仍可并行准备当前批与下一批。

`/sessions/{id}` 与列表接口也在锁内取快照，不会读到“半新半旧”的游标。

## SQLite 与重启

* `sessions(next_batch, ...)` + `confirmations` 两表，WAL 模式、
  `synchronous=FULL`；确认在 `BEGIN IMMEDIATE` 短事务内同时写确认记录和
  推进游标。
* 启动时 `restore()` 读取所有会话，按各自 `next_batch` 重新预取两槽。
* 数据库与样例挂载于独立路径（`/data/db/progress.db`、`/data/samples`），
  避免卷嵌套遮蔽。

## 实测结果

### 单元/集成测试（pytest，22 项全部通过）

```
.venv/bin/python -m pytest tests/ -q
# 22 passed in ~1.8s
```

覆盖：种子确定性、跨构建字节一致、不同种子产生不同顺序/裁切、短末批、
坏图文件名上报、gap/duplicate 确认语义、管理器重启续训与字节一致、
两槽预取与顺序门、坏图修复后同批重试、HTTP 422/409/404、全量完成，
以及取批/确认重叠回归（重复确认后取批按回包游标作答、在途取批不混代、
末批交错只返回完整末批或 409、等待构建不阻塞确认、两槽并行保持）。

### 端到端冒烟（真实 uvicorn 子进程，`scripts/smoke_e2e.py`，全 PASS）

* `BUILD_DELAY=0.3s` 人为放慢构建：debug 显示每会话恰有槽 `[0,1]`；
  首次取批 0.03s 返回（预取已就绪），且交付的必为批 0（后批先备好被门控）；
* 未确认批 0 时重复取批返回相同 `batch_sha256`；
* 确认批 0 后重复确认 → `duplicate`、游标停在 1；跳批确认 → `gap`；
* **未确认批 1 时杀掉进程再启动**：新进程会话 `next_batch=1`，重取批 1 的
  文件名、裁切坐标、逐图 sha256、解码后字节与重启前完全一致；
* 注入截断 JPEG：返回 `422 {"bad_images": ["broken.jpg"]}`，游标不动，
  重试仍 422；替换为有效 PNG 后同批成功，随后按序跑完并以 409 收尾；
* **取批/确认重叠**：重复确认 → `409 duplicate` 且回包 `next_batch=1`，
  紧随其后的取批返回批 1（与回包一致）；末批取批与确认并发时，实测只
  返回完整末批（游标=确认前）或 409，无 5xx；末批确认后新取批恒为 409。

### 并发压力（两会话同时预取）

包装构建函数计数实际并发，断言峰值不超过 2；两会话各自槽位均为
`{0,1}`，且跨会话交付仍严格按批 0→批 1 顺序。结果：
`CONCURRENCY OK (max simultaneous workers never exceeded 2)`。

另做 HTTP 层随机重叠压测（20 个会话，每会话 3 个并发取批线程与逐批
并发确认线程交错）：断言无 5xx、每个 200 回包 `batch_idx == next_batch`
且图像数与该批一致、最终取批 409。修复后 `STRESS OK`；在同一压测下
基线的失败样本为 `('mix', 3, 4)`（旧批图配新游标）。

复现：

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -I scripts/smoke_e2e.py
```

## 待补项 / 已知边界

1. **本机无 Docker 运行时**（`docker`/`docker.sock` 不可用，且当前用户无
   root 无法安装），`docker compose up --build` 未在本环境实跑；Compose
   已通过 YAML 解析核对，挂载点与环境变量与本地/冒烟配置一致，需在有
   Docker 的机器上做一次容器内验收（见下方“容器验收”步骤）。
2. 批次图像以 base64 内嵌 JSON，单机样例集足够；超大批/高分辨率场景应
   改为二进制下载端点（如 `/batches/{idx}/items/{n}`）并加压缩。
3. 取批接口在线程池 future 上同步阻塞（FastAPI 线程池承载），当前两线程
   模型下没问题；多会话高并发时应换成 `asyncio` + `run_in_executor` 并
   增加请求级超时/取消。注意：同一会话上并发确认来自不同客户端时，内存
   游标取最大值单调前移，但确认语义仍以 SQLite 为准。
4. 目前无认证与多租户隔离；训练端与服务默认部署在可信内网。
5. 样例清单变更（增删/替换文件导致大小变化）会改变 `manifest` 与派生的
   `session_id`；已持久化会话仍按旧清单参数重建，若文件被删会在构建期
   报坏图。数据集轮换建议显式新建会话，后续可加清单版本校验接口。
6. 裁切固定 224×224；若需要可配置裁切尺寸，应纳入会话参数并参与
   `session_id` 派生，避免同种子下参数漂移。

### 容器验收（需在有 Docker 的机器执行）

```bash
docker compose up --build -d
curl -fsS http://localhost:8000/health
# 浏览器打开 http://localhost:8000/docs，依次：
#   POST /sessions {"seed":42,"batch_size":3}
#   GET  /sessions/{id}/batches/next
#   POST /sessions/{id}/confirm {"batch_idx":0}
#   POST /sessions/{id}/confirm {"batch_idx":0}   -> 409 duplicate
#   GET  /sessions/{id}/batches/next               -> 批 1
docker compose logs --tail=50 batch-loader
docker compose down
```
