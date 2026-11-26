# 测试用例说明

## 1. Intranode 功能

Intranode 主要是用于单机情况下，通过 ICN Link 互联的 PPU 之间的通信。
它通常用于模型训练，或者推理中的 Prefill 阶段，主要是满足大数据量的通信需求。

### 1.1 Benchmark 测试介绍

主要是介绍一下 DeepEP 自带的 Benchmark 测试脚本使用方法
```bash
python tests/test_intranode.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 4096

-n , --num-pernode    configure ppu num per node; default is 16.
-e , --num-experts    configure number of experts; default is 256.
-k , --num-topk       configure number of topk; default is 8.
--hidden-size         configure hidden size
-t , --num-tokens     configure dispatch or combine token number

更多参数以及说明，可以使用 python tests/test_intranode.py --help 来查询

```

## 2. Internode 功能

Internode 主要是用于多机情况下，单机内 PPU 通过 ICN Link 互联，机器之间通过 RDMA 网卡互联通信的集群架构。
它通常用于模型训练，或者推理中的 Prefill 阶段，主要是满足大数据量的通信需求。

### 2.1 Benchmark 测试介绍

主要是介绍一下 DeepEP 自带的 Benchmark 测试脚本使用方法
```bash
# 设置分布式训练环境变量，以两机 internode 场景为例
MASTER_ADDR="192.168.1.100" MASTER_PORT=12345 WORLD_SIZE=2 RANK=0 python tests/test_internode.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 4096
MASTER_ADDR="192.168.1.100" MASTER_PORT=12345 WORLD_SIZE=2 RANK=1 python tests/test_internode.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 4096

# 也使用 pytorch 自带的 torchrun 运行多机测试，以两机 internode 场景为例
torchrun --master_addr 192.168.1.100 --master_port 45678 --nnodes 2 --node_rank 0 --nproc_per_node 1 ./tests/test_internode.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 4096
torchrun --master_addr 192.168.1.100 --master_port 45678 --nnodes 2 --node_rank 1 --nproc_per_node 1 ./tests/test_internode.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 4096

-n , --num-pernode    configure ppu num per node; default is 16.
-e , --num-experts    configure number of experts; default is 256.
-k , --num-topk       configure number of topk; default is 8.
--hidden-size         configure hidden size
-t , --num-tokens     configure dispatch or combine token number

更多参数以及说明，可以使用 python tests/test_internode.py --help 来查询
```

### 2.2 测试启动与退出

legacy 和 elastic 测试由节点 0 父进程持有 TCPStore，等待所有节点的 worker
退出并完成结果确认后关闭。原测试命令不变，`WORLD_SIZE` / `RANK` 仍表示节点数和节点编号。

- `DEEPEP_TEST_STORE_PORT` 默认 `MASTER_PORT + 1`（未设置时为 8362）；所有节点使用相同、空闲且可达的端口。
- `DEEPEP_TEST_EXIT_TIMEOUT` 默认 300 秒，用于父进程 Store 连接和跨节点收尾等待，不是测试总时限。

**可选：验证测试退出逻辑（供开发者使用）**

`tests/test_distributed_launcher.py` 用于检查：worker 正常或延迟退出时，TCPStore
是否保持到收尾完成；worker 报错或节点缺失时，是否正确报错。
它不执行 DeepEP 通信内核，运行上面的 DeepEP UT 不需要先执行这个脚本。

```bash
# 默认使用 Gloo，检查正常退出、延迟退出、worker 失败和节点缺失超时
python tests/test_distributed_launcher.py
# 使用 NCCL，额外覆盖 torch heartbeat 的退出路径，需要 GPU/PPU 环境
DEEPEP_LAUNCHER_TEST_BACKEND=nccl python tests/test_distributed_launcher.py
```

## 3. Low Latency 功能

Low Latency 主要是用于模型推理的 Decoding 场景，适用场景比较灵活，包括单机内 PPU 通过 ICN Link 或者 RDMA 互联，或者是机器之间通过 RDMA 网卡互联通信的集群架构。

### 3.1 Benchmark 测试介绍

主要是介绍一下 DeepEP 自带的 Benchmark 测试脚本使用方法

```bash
# 设置分布式训练环境变量，以两机场景为例
MASTER_ADDR="192.168.1.100" MASTER_PORT=12345 WORLD_SIZE=2 RANK=0 python ./tests/test_low_latency.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 128
MASTER_ADDR="192.168.1.100" MASTER_PORT=12345 WORLD_SIZE=2 RANK=1 python ./tests/test_low_latency.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 128

# 也使用 pytorch 自带的 torchrun 运行多机测试，以两机场景为例
torchrun --master_addr 192.168.1.100 --master_port 45678 --nnodes 2 --node_rank 0 --nproc_per_node 1 ./tests/test_low_latency.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 128
torchrun --master_addr 192.168.1.100 --master_port 45678 --nnodes 2 --node_rank 1 --nproc_per_node 1 ./tests/test_low_latency.py --num-pernode 8 --num-experts 256 --num-topk 8 --hidden-size 7168 --num-tokens 128

-n , --num-pernode    configure ppu num per node; default is 16.
-e , --num-experts    configure number of experts; default is 256.
-k , --num-topk       configure number of topk; default is 8.
--hidden-size         configure hidden size
-t , --num-tokens     configure dispatch or combine token number
--ll-with-icn {0,1}   enable ICN Link for low latency kernel
--allow-mnnvl         Allow Multi-Node ICN Link for communication
--use-fabric          Enable fabric mode
--use-fp8             use fp8 data type to dispatch; default is false.
--use-int8            use int8 quant data type to dispatch; default is false.
--use-mxfp4           use mxfp4 quant data type to dispatch; default is false.

更多参数以及说明，可以使用 python ./tests/test_low_latency.py --help 来查询
```
