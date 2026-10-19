"""
把 jsonl 语料打包成定长 token 块，供预训练使用。

做三件事：
  1. 逐行读 jsonl -> 分词 -> 每篇文档末尾补一个 EOS
  2. 贪心装箱：文档首尾相接，填满长度正好 = block_size 的块。
     一篇文档的尾巴不丢，留给后面的文档来填；只有全局最后剩下的零头才丢。
  3. 按文档切分 train / val / test，各自打包，写成扁平的 int32 .npy

产出的 .npy 是「扁平 token 流」，长度 = n_blocks * block_size + 1。
多出来的那 1 个 token 是为了让最后一个样本的 y 也取得到（y 比 x 右移一位），
所以整条流水线里一个 PAD 都不需要，训练那边不用加 ignore_index。

用法：
    # 先拿几万行试跑，确认数据长相没问题
    python pack_pretrain_data.py --max_lines 20000 --output_prefix ./data/smoke

    # 正式跑
    python pack_pretrain_data.py --input ./data/pretrain_t2t_mini.jsonl

输出：./data/pretrain_train.npy / _val.npy / _test.npy
"""
import argparse
import json
import os
import random
import time
from array import array

import numpy as np

from Qwen_vocab import get_tokenizer, get_vocab_size

HERE = os.path.dirname(os.path.abspath(__file__))

# 攒够这么多块就落一次盘。内存占用与语料大小无关。
FLUSH_BLOCKS = 200_000


class BlockStream:
    """把定长块攒成一条扁平的 int32 流，攒够一批就写盘。

    样本是 x = stream[i*B : i*B+B]、y = stream[i*B+1 : i*B+B+1]，
    最后一个样本的 y 要取到下标 n*B，所以流长必须是 n*B + 1。
    """

    def __init__(self, raw_path, block_size):
        self.raw_path = raw_path
        self.block_size = block_size
        self.f = open(raw_path, 'wb')
        self.buf = np.empty(FLUSH_BLOCKS * block_size, dtype=np.int32)
        self.filled = 0
        self.n_blocks = 0

    def add(self, block):
        b = self.block_size
        if self.filled + b > self.buf.size:
            self._flush()
        self.buf[self.filled:self.filled + b] = block
        self.filled += b
        self.n_blocks += 1

    def _flush(self):
        if self.filled:
            self.buf[:self.filled].tofile(self.f)
            self.filled = 0

    def finish(self, tail_token, npy_path):
        """补上末尾那 1 个 token，然后把裸数据转成 .npy，返回 token 总数。"""
        if self.n_blocks == 0:
            self.f.close()
            os.remove(self.raw_path)
            np.save(npy_path, np.zeros(0, dtype=np.int32))
            return 0

        # 补上末尾那 1 个 token（让最后一个样本的 y 取得到），再落盘
        if self.filled + 1 > self.buf.size:
            self._flush()
        self.buf[self.filled] = tail_token
        self.filled += 1
        self._flush()
        self.f.close()

        n_tokens = self.n_blocks * self.block_size + 1
        # 用 memmap 读回来再存 .npy：语料再大也不会把整个数组读进内存
        raw = np.memmap(self.raw_path, dtype=np.int32, mode='r')
        np.save(npy_path, raw[:n_tokens])
        del raw
        os.remove(self.raw_path)
        return n_tokens


class SplitPacker:
    """某个 split 自己的装箱状态：buf 就是那个还没填满的块。"""

    def __init__(self, stream, block_size):
        self.stream = stream
        self.block_size = block_size
        self.buf = []

    def feed(self, ids):
        b = self.block_size
        pos, n = 0, len(ids)
        # 只要剩下的 token 还够填满当前这块，就产出一块
        while n - pos >= b - len(self.buf):
            take = b - len(self.buf)
            self.buf.extend(ids[pos:pos + take])
            self.stream.add(self.buf)
            pos += take
            self.buf = []
        # 不够了，剩下的挂在这个 buf 上等后面的文档来填
        self.buf.extend(ids[pos:])


def parse_args():
    p = argparse.ArgumentParser(description="把 jsonl 语料打包成定长 token 块")
    p.add_argument("--input", default=os.path.join(HERE, "data", "pretrain_t2t_mini.jsonl"),
                   help="输入的 jsonl（每行一个 {\"text\": ...}，也兼容 {\"content\": ...}）")
    p.add_argument("--output_prefix", default=os.path.join(HERE, "data", "pretrain"),
                   help="输出前缀，会生成 <prefix>_train.npy / _val.npy / _test.npy")
    p.add_argument("--block_size", type=int, default=256, help="每块的 token 数，要和模型 seq_len 一致")
    p.add_argument("--min_tokens", type=int, default=8,
                   help="短于这个长度的文档直接丢掉（含 EOS），避免一堆只有 EOS 的碎片")
    p.add_argument("--val_ratio", type=float, default=0.004, help="验证集按文档切分的比例")
    p.add_argument("--test_ratio", type=float, default=0.001, help="测试集按文档切分的比例")
    p.add_argument("--max_lines", type=int, default=0, help="只读前 N 行，0 = 全部（试跑用）")
    p.add_argument("--seed", type=int, default=42, help="切分用的随机种子，保证可复现")
    p.add_argument("--keep_tail", action="store_true",
                   help="保留全局最后一个不满的块（补 PAD）。"
                        "注意：开了这个就必须在训练里用 ignore_index 屏蔽 PAD，否则最后一块会教模型输出 PAD")
    return p.parse_args()


def main():
    args = parse_args()
    B = args.block_size

    if not os.path.isfile(args.input):
        raise SystemExit(f"找不到输入文件：{args.input}")

    tokenizer = get_tokenizer()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id
    # ★ 打印 get_vocab_size()（= max id + 1），不是 len(tokenizer)。两者不一样：
    #   Yi 的 len() 是 63994，max id 是 63999。这里显示错会让人把模型建小。
    print(f"词表大小 {get_vocab_size(tokenizer)} "
          f"(len={len(tokenizer)}, max_id={max(tokenizer.get_vocab().values())})   "
          f"eos_id = {eos_id}   pad_id = {pad_id}")
    print(f"block_size = {B}   输入 = {args.input}")
    print(f"切分比例：val {args.val_ratio}  test {args.test_ratio}   （按文档切，同一篇不会跨 train/val）")
    print("-" * 60)

    splits = ["train"]
    if args.val_ratio > 0:
        splits.append("val")
    if args.test_ratio > 0:
        splits.append("test")

    streams = {s: BlockStream(f"{args.output_prefix}_{s}.npy.raw", B) for s in splits}
    packers = {s: SplitPacker(streams[s], B) for s in splits}

    lengths = array('i')          # 每篇文档的 token 数（含 EOS）
    n_docs = 0                    # 有效文档数
    n_too_short = 0               # 太短被丢
    n_bad = 0                     # 空行 / json 报错 / 没有 text 字段
    n_tokens_total = 0

    rng = random.Random(args.seed)
    t0 = time.time()

    with open(args.input, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if args.max_lines and line_no >= args.max_lines:
                break

            # 每一行都推进一次随机数，保证切分结果可复现
            r = rng.random()

            line = line.strip()
            if not line:
                n_bad += 1
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            text = obj.get("text") or obj.get("content") or ""
            if not isinstance(text, str) or not text.strip():
                n_bad += 1
                continue

            # 分词；不要让 tokenizer 自己插特殊符，EOS 我们手动加
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            ids.append(eos_id)

            if len(ids) < args.min_tokens:
                n_too_short += 1
                continue

            lengths.append(len(ids))
            n_docs += 1
            n_tokens_total += len(ids)

            if r < args.test_ratio:
                split = "test"
            elif r < args.test_ratio + args.val_ratio:
                split = "val"
            else:
                split = "train"
            packers[split].feed(ids)

            if (line_no + 1) % 100_000 == 0:
                used = time.time() - t0
                print(f"  行 {line_no + 1:>10,}   文档 {n_docs:>9,}   "
                      f"token {n_tokens_total:>13,}   块 {sum(s.n_blocks for s in streams.values()):>8,}   "
                      f"{used:6.0f}s  ({n_tokens_total / max(used, 1e-9):,.0f} tok/s)")

    print("-" * 60)
    print(f"读完 {args.input}：耗时 {time.time() - t0:.0f}s")

    # 收尾：按 split 出 .npy，并记下各自丢掉的全局零头
    print("\n================ 打包结果 ================")
    for s in splits:
        tail_len = len(packers[s].buf)     # 全局最后一个不满的块
        if args.keep_tail and tail_len:
            # 把零头用 PAD 补满，当成一个正常的块喂进去
            packers[s].feed([pad_id] * (B - tail_len))
            print(f"  {s:>5}: 保留了末尾那个不满的块（{tail_len} 个真实 token + PAD 补齐）"
                  f" —— 记得训练里加 ignore_index")
        npy_path = f"{args.output_prefix}_{s}.npy"
        n_tokens = streams[s].finish(eos_id, npy_path)
        n_blocks = (n_tokens - 1) // B if n_tokens else 0
        print(f"  {s:>5}: {n_blocks:>9,} 块  {n_tokens:>13,} 个 token  -> {npy_path}")
        if tail_len and not args.keep_tail:
            print(f"          （丢掉了全局末尾零头 {tail_len} 个 token）")

    # 顺手看一眼数据长相：把块 decode 回文本
    print("\n================ 数据长这样（decode 前 200 字）================")
    for s in splits:
        npy_path = f"{args.output_prefix}_{s}.npy"
        arr = np.load(npy_path, mmap_mode="r")
        if arr.size < B + 1:
            print(f"  [{s}] 数据太少，跳过")
            continue
        mid = (arr.size // B // 2) * B
        for label, start in (("第一块", 0), ("中间某块", mid)):
            text = tokenizer.decode(np.asarray(arr[start:start + B]).tolist())
            print(f"  [{s} / {label}] {text[:200]!r}")

    # 长度分布统计 —— 这是决定 block_size 和要不要打包的依据
    print("\n================ 文档长度分布（含 EOS）================")
    if not lengths:
        print("  没有有效文档")
        return
    arr = np.asarray(lengths, dtype=np.int64)
    p50, p90, p99 = np.percentile(arr, [50, 90, 99])
    short_mask = arr < B
    print(f"  有效文档 {n_docs:,}   丢弃(太短) {n_too_short:,}   跳过(空/坏行) {n_bad:,}")
    print(f"  token 总数 {n_tokens_total:,}")
    print(f"  平均长度（按 token 加权）{n_tokens_total / n_docs:.1f}")
    print(f"  P50 {p50:.0f}   P90 {p90:.0f}   P99 {p99:.0f}   最长 {arr.max()}")
    print(f"  长度 < {B} 的文档：{int(short_mask.sum()):,} 篇，占 "
          f"{int(arr[short_mask].sum()) / n_tokens_total * 100:.1f}% 的 token")
    print("  读法：这个百分比高，说明短文档多，不打包就会浪费大量 padding；")


if __name__ == "__main__":
    main()
