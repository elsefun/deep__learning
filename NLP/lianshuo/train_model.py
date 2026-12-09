"""
CR Transformer 预训练。

存档不再叫 best_model.pth 了 —— 以后会有好几个架构版本，一个名字装不下。
命名规则：<脚本所在目录>/model/<RUN_NAME>/ 下面（RUN_NAME 当前是
minimind_pretrain_10L_yi_cos20260924）

    ckpt_a.pth   训练现场（参数 + 优化器 + 学习率 + AMP scale + 进度），A/B 轮换
    ckpt_b.pth   同上，另一个槽位。这两份一起用，保证任何时刻都留着一份完整的旧档
    <RUN_NAME>.pth   只有参数，推理/测试加载这个（文件名跟着 RUN_NAME 走）。83.27M
                 参数换算下来约 333 MB，不用拖上 AdamW 那两个动量（约 666 MB）
                 —— 训练现场那份合计约 1.0 GB。
    train.log    终端输出的完整副本。★ 每次启动追加一段，不覆盖。

换架构 / 换数据 / 换超参，只改下面那个 RUN_NAME，存档各自进独立文件夹，永不互相覆盖。

已留档的旧版本（名字里就写着差异，不会互相覆盖）：
    minimind_pretrain_2L_qwen_20260919/     2 层 + Qwen 151k 词表，训到 loss 3.97 / val_acc 0.290
    minimind_pretrain_NAN_20260916/         那次 swigelu 炸 nan 的死档
    minimind_pretrain_10L_yi/               10 层 Yi 词表，ReduceLROnPlateau + 早停。
                                            跑到 137,600 批（占 3 轮预算的 17.6%）时
                                            被早停掐断，val_loss 3.0715 / val_acc 0.4123。
                                            死因见下面 LR 配置处的长注释。

★ 2026-09-24 的两处改动（换 RUN_NAME 就是因为这个）：
    1. 关掉早停。上一轮 train_loss 3.01 vs val_loss 3.07，间隔只有 0.06 —— 零过拟合。
       早停防的是过拟合，这里的前提根本不成立，白白掐掉了一个还在降的模型。
    2. ReduceLROnPlateau 换成 warmup + 余弦退火。验证 loss 噪声约 ±0.017，而
       ReduceLROnPlateau 的判定阈值只有 0.0003（比噪声小 50 倍），等于听噪声指挥；
       它把 LR 提前压到地板，然后早停又把"低 LR 造成的平台"判成了收敛。
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import math
import os
import sys
import time
import unicodedata
from tqdm import tqdm
from torch.optim import AdamW
import random
import numpy as np

# ⚠ 这里不要 from rich import print：rich 会按终端宽度折行、加颜色，
#   定宽对齐的日志一折行就全乱了。用内置 print。
from CR_Transformer import *
from create_datasets import *
from Qwen_vocab import *

# ==================== 运行标识 ====================
# ★ 全部路径都挂在 HERE 上（脚本自己所在的目录），不挂在工作目录上。
#   用 './data' 这种写法的话，路径会按「你在哪个目录敲的命令」解析：
#   终端里 cd 到 NLP/lianshuo 跑是对的，但 PyCharm 默认工作目录是项目根
#   （F:\deep learning__venv），./data 就会去找 F:\deep learning__venv\data
#   ——那个目录不存在，直接报「找不到 pretrain_train.npy」。
#   锚在 __file__ 上之后，从哪个目录、用什么方式启动，结果全都一样。
#   （pack_pretrain_data.py 第 34 行用的是同一套写法，保持一致。）
HERE = os.path.dirname(os.path.abspath(__file__))

# 存档路径里带着 RUN_NAME，所以换架构/换数据只要改这个名字，
# 新旧存档天然隔离，不会出现「拿 v2 的模型去 load v1 的存档」。
RUN_NAME = 'minimind_pretrain_10L_yi_full_20261122'
RUN_DIR = os.path.join(HERE, 'model', RUN_NAME)
CKPT_PATHS = (os.path.join(RUN_DIR, 'ckpt_a.pth'), os.path.join(RUN_DIR, 'ckpt_b.pth'))
# 文件名从 RUN_NAME 推出来，不再手抄一遍：
#   上面第 44 行说「换架构只要改名字」，可名字在这里被抄了第二份之后，
#   改 RUN_NAME 就只改了目录、改不到文件名 —— 存档会躺在 minimind_pretrain\
#   文件夹里叫 minimind_pretain.pth，下次 load 直接找不到。
MODEL_PATH = os.path.join(RUN_DIR, RUN_NAME + '.pth')   # 只有参数，给推理用
SAVE_EVERY = 1000                                   # 每多少个 batch 存一次档

# 优化器 / 学习率超参（放在这里方便和 RUN_NAME 一起记录）
# ★ 2026-09-20 从 1e-3 降到 5e-4。上次在 1e-3 下稳定跑到 loss 3.97 的那个模型是
#   2 层、主体 12.2 M；现在是 10 层、主体 50.5 M。层数变深、主体变大，梯度路径
#   更长，同一个 LR 早期发散的概率明显上升。而且每步只喂 4×256 = 1024 个 token，
#   梯度噪声大，本来也不该往高 LR 走。
#   注意：改了这个就等于换了超参，RUN_NAME 已经跟着改了（按文件头的约定）。
LR = 5e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
WARMUP_STEPS = 500                # 前 500 步 lr 从 0 线性升到 LR，之后交给余弦退火

# ★★ 学习率调度 = warmup + 余弦退火（2026-09-24 换掉了 ReduceLROnPlateau）
#
#   换掉的原因 —— 上一轮就是这么死的：
#     验证集每次只抽 20 批（约 2 万 token），val_loss 的噪声约 ±0.017。而
#     ReduceLROnPlateau 的判定阈值是 best × (1 - 1e-4) ≈ 0.0003 —— **比噪声小 50 倍**。
#     等于闭着眼睛按快门：模型还在正常进步，它已经连判 4 次"没提升"然后减半。
#     而 5e-4 降到 1e-4 只需要 3 次减半，所以 LR 很早就躺在地板上了，剩下的训练
#     全是在"用 30 km/h 倒库"—— 能倒到车位附近，但每次都冲过头，停不进最里面。
#     最后早停又把「低 LR 造出来的平台」判成了收敛。两个机制来回喂饭，自证预言。
#
#   换成余弦退火之后好在哪：
#     - LR 是「步号的纯函数」，不参与任何"看验证集做决定"的环节，噪声影响不到它
#     - 两头平、中间陡：前期高 LR 探索够久，后期能一路降到 MIN_LR 真正落位
#     - 续训只要知道 gstep 就能算出 LR，不需要把调度器状态存进存档（少一类续训踩坑）
MIN_LR = 5e-5                     # 余弦退火的终点。★ 1e-4 太大了：最后那段就是靠
                                  # LR 足够小才能真正滑进谷底，这是 cosine 收益的来源。
                                  # 原来那次把地板设在 1e-4，等于车最后也只能用 10 km/h 倒库。

#设置全局调用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ★ 2026-11-03：CUDA 上也改用 bfloat16，不再用 float16。
#   起因：109,530 批 loss 直接变 nan。证据是「fp32 验证集好好的、fp16 训练前向炸了」——
#   典型的数值溢出，不是模型学坏。float16 的上限只有 65504，bf16 的指数位和 fp32
#   一样（8 位），上限约 3.4e38，那个天花板根本不存在；下限也比 fp16 小得多。
#   代价：尾数 10 位 -> 7 位，精度略低，预训练这个量级基本无感。
#   bf16 不需要 loss scaling（它本来就不会溢出），所以 scaler 关掉。
#   CPU 上 float16 的 autocast 支持很差（矩阵乘会直接报错），本来就用 bf16。
AMP_DTYPE = torch.bfloat16
scaler = torch.amp.GradScaler(device.type, enabled=(AMP_DTYPE == torch.float16))

#定义全局参数
d_model = 512                    #模型维度
heads = 8                        #Q 的头数
# ★ GQA：K/V 只留 4 个头，每 2 个 Q 头共用 1 组 K/V。
#   注意 d_k = d_model // heads = 64 不变（不是 512/4=128），K/V 每个头也是 64 维。
#   省下 W_K/W_V 一半的宽度，每层少 0.26 M 参数，KV cache 也小一半。
#   代价：细胞状态总宽度从 8*64=512 降到 4*64=256 —— 复习机制的容量跟着减半。
#   想要标准多头注意力就写 KV_HEADS = None。
KV_HEADS = 4
dropout = 0.1                    #dropout概率

# 层数与「哪几层带细胞状态」。
# ★ 从 2 层加到 10 层。为什么是 10：换 Yi 词表后显存从 3.94G 降到 2.19G（6层），
#   10 层才 2.84G，而主体参数 57.9M —— 按数据受限缩放律（重复 4 轮约等于 1.06B
#   有效 token），正好卡在数据能吃满的位置。再往上加层数据就跟不上了，会欠拟合。
N_LAYERS = 10
CELL_LAYERS = (0,)

# 输出层与词嵌入共享权重。实测（2层 seq256）：不绑 b=2 就溢出（3.29GB），
# 绑上之后 b=4 才 2.51GB 还快 2.2 倍。这张卡上没有不绑的余地。
TIE_WEIGHTS = True

# ★ 2026-11-22：换全量语料，epochs = 1。
#   全量 17.79 亿 token（mini 的 6.7 倍），主体 50.5M -> 35 token/参数，
#   已经超过 Chinchilla 的 20，**跑 1 轮就够**，第 2 轮开始就是重复喂了。
#   相比上一版（5 × 2.67 亿 = 13.3 亿，其中 80% 是重复），
#   这一版用多 ~35% 的时间换 6.7 倍的独特数据 —— 这是当前唯一能大幅改善的方向。
#   代价：1 轮约 25~30 天（按 1.2~1.5 s/批、约 174 万批估算）。
epochs = 1                       #训练轮数
batch_size = 4                   #批量大小（实测 b=4 比 b=2 快 2.2 倍，显存还更低）
# ★ 换成 Yi-6B 分词器（63,994）。原来的 get_qw_tokenizer() 是 151,646，
#   实测两者压缩率完全一样（1.65 字符/token），但 Qwen 的嵌入表大 44.8M 参数。
#   想切回去就把这行改回 get_qw_tokenizer()，同时数据也要重切（索引不一样）。
my_tokenizer = get_tokenizer()   #获取分词器
# ★ 必须用 get_vocab_size()（= max id + 1），不能用 len(tokenizer)！
#   Yi 的 len() 是 63994，但 max id 是 63999 —— 特殊符插在中间，把最后 6 个
#   普通 token 顶到 63994~63999。用 len() 建模型，训练时第一个越界 id 就会炸
#   CUDA device-side assert。详见 Qwen_vocab.py 里 get_vocab_size 的 docstring。
vocab_size = get_vocab_size(my_tokenizer)   #词汇表大小,输出维度

#数据加载
# ★ 用 mmap_mode='r'：文件留在磁盘上，只有真正被切片碰到的那几 KB 页才进内存。
#   全量 np.load 的话约 6.9GB 会直接把这个 15.9GB 的机器撑爆（进程 RSS 和文件大小无关了）。
#   前提是固态硬盘 —— 机械盘上随机读 4KB 页会慢 100 倍。
BLOCK_SIZE = 256                 #必须和 pack_pretrain_data.py 的 --block_size 一致
DATA_DIR = os.path.join(HERE, 'data')
# ★ 换分词器后 token 的「编号」全变了，老的 npy 一个都不能用，必须重切。
#   这个前缀要和打包时的 --output_prefix 对上，否则会安静地读到旧词表的数据 ——
#   编号还能跑（都在词表范围内），但每个 id 对应的字完全不同，等于喂噪声。
#   所以不叫 'pretrain' 而叫 'pretrain_yi'，从文件名上就隔离开。
DATA_PREFIX = 'pretrain_yi_full'


def load_tokens(split):
    path = os.path.join(DATA_DIR, f'{DATA_PREFIX}_{split}.npy')
    if not os.path.isfile(path):
        raise SystemExit(
            f'找不到 {path}\n'
            f'先跑打包：python pack_pretrain_data.py --input ./data/pretrain_t2t_mini.jsonl '
            f'--output_prefix ./data/{DATA_PREFIX}\n'
            f'（换 --block_size 的话记得同步改上面的 BLOCK_SIZE）')
    arr = np.load(path, mmap_mode='r')
    # 存档长度是 n_blocks*BLOCK_SIZE+1。对不上说明打包时用的 block_size 和这里不一致，
    # 而这种错误不会报错，只会安静地切出错的样本 —— 所以在这里拦一道。
    if (arr.size - 1) % BLOCK_SIZE != 0:
        raise SystemExit(
            f'{path} 长度 {arr.size:,} 对不上 BLOCK_SIZE={BLOCK_SIZE}：'
            f'(len-1) % {BLOCK_SIZE} = {(arr.size - 1) % BLOCK_SIZE}\n'
            f'多半是打包时用了别的 --block_size，改回去或者改这里。')
    print(f'  {path}  {arr.size:,} token  ->  {(arr.size - 1) // BLOCK_SIZE:,} 个样本  (mmap，不占内存)')
    return arr


train_data = load_tokens('train')
val_data = load_tokens('val')
test_data = load_tokens('test')

def build_model():
    """建模型并设好 EOS。三处（训练/测试/生成）都用这个，避免哪里忘了设 eos_id，
       结果同一个存档在不同入口跑出不一样的结果。"""
    model = Decoders(DecoderLayer(d_model, heads, dropout, kv_heads=KV_HEADS),
                     d_model, vocab_size, dropout,
                     n_layers=N_LAYERS, cell_layers=CELL_LAYERS)
    if TIE_WEIGHTS:
        # 输出层和词嵌入共享同一块权重。换成 Yi 词表（63994）后这两张矩阵各占
        # 3277 万参数，绑在一起省掉一半：fp32 参数/梯度/Adam m,v 四笔加起来省 0.52 GB。
        # （用 Qwen 的 151646 时这个数是 1.24 GB —— 换词表省下的显存主要就来自这里。）
        model.output.weight = model.embedding.embedd.weight
    # ★ 设了 eos_id，前向时会自动在每篇文档的边界把细胞状态清零。
    #   打包后的一个块里塞了好几篇文档，不设的话第二篇会继承第一篇的复习状态。
    model.eos_id = my_tokenizer.eos_token_id
    return model.to(device)


#mask方法
def create_mask(Q_or_K):
    #要用embedding前的二维张量
    b, s = Q_or_K.size()
    mask = torch.tril(torch.ones((s, s),device=Q_or_K.device))

    return mask



# ==================== 断点续训 ====================
# 每 SAVE_EVERY 个 batch 存一次档，A/B 两个槽位轮换：
# 这次写的是「上一次之前」那份，所以不管写到哪一步断电，手上永远有一份完整的存档。


def atomic_save(obj, path, retries=10, delay=0.5):
    """先写临时文件再改名。改名是原子操作，写到一半断电也不会毁掉槽位里旧的那份。

    ★ 2026-11-28：Windows 上 os.replace 可能被**瞬时文件锁**打断，最典型的是
      Defender 实时扫描刚写完的大文件。实测第 410,000 批（全程 23.6%）时炸过一次：
      `.tmp` 已经完整写好，改名却报 WinError 32「另一个程序正在使用此文件」，
      整个训练进程当场退出。
      这里改成重试：间隔 0.5s、1.0s、1.5s… 最长总共等 27.5s，足够杀软扫完。
      仍然失败才抛异常（真的写不进去，不能假装成功）。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + '.tmp')
    last = None
    for i in range(retries):
        try:
            os.replace(path + '.tmp', path)
            return
        except PermissionError as e:
            last = e
            time.sleep(delay * (i + 1))
    raise last


def load_params(model, path=None):
    """推理/测试用：只加载参数，不带优化器那一坨。"""
    path = path or MODEL_PATH
    if not os.path.isfile(path):
        raise SystemExit(f'找不到参数文件 {path}，先把训练跑起来再说')
    model.load_state_dict(torch.load(path, map_location=device))
    print(f'  已加载参数 {path}')
    return model


def model_signature(model):
    """给存档盖个章。以后换架构忘了改 RUN_NAME 时，
       load 会直接报错说哪一项对不上，而不是闷头加载出一堆形状错误。"""
    return {
        'run_name': RUN_NAME,
        'model':    f'{type(model).__module__}.{type(model).__name__}',
        'layer':    f'{type(model.layers[0]).__module__}.{type(model.layers[0]).__name__}',
        'layers':   len(model.layers),
        # 哪几层带细胞状态也要记。同样 2 层，一层挑(0,)一层挑(1,)是两个模型，
        # 不记的话加载会静默地跑出错误结果。
        'cell_layers': tuple(getattr(model, 'cell_layers', ())),
        # 绑不绑权重也是架构的一部分，直接从模型上读，不另设一个可能忘改的配置项
        'tie_weights': model.output.weight is model.embedding.embedd.weight,
        'd_model':  d_model,
        'heads':    heads,
        # ★ GQA 的 K/V 头数也是架构的一部分。不记的话，把 KV_HEADS 从 4 改成 None
        #   再想接着旧存档训，load_state_dict 会撞上 W_K 的 [512,512] vs [256,512]
        #   尺寸错配 —— 会报错，但报的是「谁跟谁对不上」这种底层信息，不如在这里先拦。
        'kv_heads': getattr(model.layers[0], 'kv_heads', heads),
        # ★ 前馈层也是架构的一部分。原来 512→1024→2048→512 是 W_1/W_2/W_3 串联，
        #   现在是 SwiGLU 的 W_gate/W_up/W_down —— 名字和形状全变了，不记的话
        #   改回旧版（或换 d_ff）再想接着存档训，load_state_dict 会撞尺寸错配。
        'ffn':      (f'SwiGLU(d_ff={model.layers[0].FF.d_ff})'
                     if hasattr(model.layers[0].FF, 'W_gate') else 'MLP(1024,2048)'),
        'vocab':    vocab_size,
    }


def save_checkpoint(path, slot, model, optimizer, scaler,
                    epoch, batch_idx, best_acc, model_wrong):
    """存的是「训练现场」，不只是参数 —— 少了 optimizer/scaler，
       恢复出来的是一个参数对、但动量清零、梯度缩放错位的模型。

       ★ 2026-09-24：不再存 scheduler。LR 现在是 gstep 的纯函数（见 lr_factor），
         只要知道跑到第几步就能算出来，没有必要存 —— 少一类"续训时调度器状态
         对不上"的坑，也少一次 load_state_dict 的兼容性问题。

       ★ 落盘前先验一遍参数是否全为有限值。模型一旦训炸（loss=nan），
       A/B 双槽会在 2000 批之内被垃圾填满，最后一份干净存档就被永久覆盖了
       —— 2026-09-16 实测就是这么丢掉唯一回滚点的。宁可整个检查点都不写。
       返回 True = 确实写了，False = 被拦下了。"""
    sd = model.state_dict()
    bad = [k for k, v in sd.items() if not torch.isfinite(v).all()]
    if bad:
        print(f'  ⚠ 存档被拦截：{len(bad)}/{len(sd)} 个张量含 nan/inf，'
              f'拒绝覆盖 {os.path.basename(path)}（保住上一个干净点）')
        return False

    atomic_save({
        'signature': model_signature(model),
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),    # AdamW 的一阶/二阶动量
        'scaler': scaler.state_dict(),          # AMP 的动态 loss scale
        'epoch': epoch,                         # 正在跑第几轮（0 起）
        'batch_idx': batch_idx,                 # 这一轮里已经跑完多少批（0 起）
        'best_acc': best_acc,                   # 早停用的两个计数
        'model_wrong': model_wrong,
        'ckpt_slot': slot,                      # 记下这次写的槽位，下次写另一个
        'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }, path)
    return True


def load_checkpoint(model):
    """两个槽位按时间倒序试，挑第一个「能读出来 + 架构对得上 + 参数是好的」的。
       都读不出来（或架构对不上、或已损坏）就返回 None，从头训。"""
    exist = sorted((p for p in CKPT_PATHS if os.path.exists(p)),
                   key=os.path.getmtime, reverse=True)
    want = model_signature(model)
    for path in exist:
        try:
            ckpt = torch.load(path, map_location=device)
        except Exception as e:
            print(f'  存档 {path} 读不出来（{e}），换另一个槽位')
            continue
        got = ckpt.get('signature', {})
        diff = [f'{k}: 存档={got.get(k)!r} 当前={v!r}'
                for k, v in want.items() if got.get(k) != v]
        if diff:
            print(f'  存档 {path} 的架构对不上，跳过：')
            for d in diff:
                print(f'    {d}')
            continue
        # ★ 训炸之后存下来的档，参数全是 nan。它架构完全对得上，所以上面两道闸
        #   全都拦不住它 —— 读进来会"看起来续训成功了"，然后 200 批内再炸一次。
        #   2026-09-17 就是这么把一晚上搭进去的。这里主动验一遍参数。
        bad = [k for k, v in ckpt.get('model', {}).items() if not torch.isfinite(v).all()]
        if bad:
            print(f'  存档 {path} 已损坏（{len(bad)} 个张量含 nan/inf），跳过，换另一个槽位')
            continue
        return path, ckpt
    return None


# ==================== 日志 ====================
# 定宽对齐输出。中文是全角字符占 2 列，所以要按显示宽度算，不能按 len() 算。
LOG_WIDTH = 117          # = 2 缩进 + 各列宽度 106 + 列间 9 个空格
LOG_EVERY = 200          # 每多少个 batch 打一行日志（顺便跑一次验证集）
VAL_MAX_BATCHES = 20     # 验证集最多跑多少批就收手。
                         # 验证集 108 万 token、训练集 2.66 亿 token，比例 1:246，
                         # 但每 200 个训练批（800 样本）就跑完整验证集（4225 样本）的话，
                         # 验证开销是训练的 5.3 倍 —— 一晚上全花在验证上了。
                         # 截断到 20 批（80 样本）够估计 loss/acc 了，开销降到 10%。


def dw(s):
    """字符串的显示宽度：全角字符算 2 列"""
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)


def cell(s, width, align='>'):
    s = str(s)
    n = width - dw(s)
    if n <= 0:
        return s
    return (' ' * n + s) if align == '>' else (s + ' ' * n)


def hms(sec):
    sec = int(max(sec, 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def rule(ch='-'):
    print(ch * LOG_WIDTH)


LOG_PATH = os.path.join(RUN_DIR, 'train.log')


class Tee:
    """把 stdout 同时写一份到 train.log。

    ★ 2026-09-24 加的。上一轮只有终端输出、没落盘，事后想查「学习率是第几批掉到
      地板的」完全查不到 —— 终端一关就没了，而那个信息恰恰是判断"该不该续训、
      死因是什么"的关键。加了这个之后 train.log 里有完整历史。

    文件那一路写成 best-effort（吞掉异常）：磁盘满、权限不对、被别的程序占住，
    都不该让一个要跑 10 天的任务当场挂掉。终端那一路照旧，出错还是要报。
    """

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, 'a', encoding='utf-8', buffering=1)   # 追加，不覆盖历史
        self.out = sys.stdout

    def write(self, s):
        try:
            self.f.write(s)
        except Exception:
            pass
        self.out.write(s)

    def flush(self):
        try:
            self.f.flush()
        except Exception:
            pass
        self.out.flush()


# 列宽：(表头, 宽度, 对齐)
LOG_COLS = [
    ('轮次/批次', 17, '<'),
    ('训练loss',   10, '>'),
    ('学习率',     10, '>'),
    ('验证loss',   10, '>'),
    ('验证acc',    10, '>'),
    ('PPL',         9, '>'),
    ('best_acc',   10, '>'),
    ('速度',       12, '>'),
    ('已用',        9, '>'),
    ('剩余',        9, '>'),
]


def print_table_header():
    print('  ' + ' '.join(cell(h, w, a) for h, w, a in LOG_COLS))
    rule()


def print_log_row(epoch, batch_idx, steps, loss, lr, val_loss, val_acc,
                  best_acc, tok_per_s, elapsed, eta):
    # 刚开始训时 loss ≈ ln(151646) ≈ 11.9，e^11.9 ≈ 15 万，位数会撑破那一列。
    # 超过 5 位就改用科学计数法，保证列宽永远是工整的。
    if val_loss is None:
        ppl = '-'
    else:
        p = math.exp(min(val_loss, 20))
        ppl = f'{p:.3g}' if p >= 1e5 else f'{p:.1f}'
    vals = [
        f'{epoch + 1}/{epochs} {batch_idx + 1}/{steps}',
        f'{loss:.4f}',
        f'{lr:.2e}',
        f'{val_loss:.4f}' if val_loss is not None else '-',
        f'{val_acc:.4f}' if val_acc is not None else '-',
        ppl,
        f'{best_acc:.4f}',
        f'{tok_per_s / 1000:.1f}k tok/s' if tok_per_s >= 1000 else f'{tok_per_s:.0f} tok/s',
        hms(elapsed),
        hms(eta),
    ]
    print('  ' + ' '.join(cell(v, w, a) for (h, w, a), v in zip(LOG_COLS, vals)))


def print_run_header(model, train_loader, val_loader, optimizer):
    n_param = sum(p.numel() for p in model.parameters())
    block = train_loader.dataset.block_size
    steps = len(train_loader)
    if device.type == 'cuda':
        prop = torch.cuda.get_device_properties(0)
        dev_line = f'cuda  ({prop.name}, {prop.total_memory / 1024 ** 3:.1f} GB)'
    else:
        dev_line = 'cpu'
    rule('=')
    print(f'  预训练   {RUN_NAME}')
    rule('=')
    print(f'  设备       {dev_line}')
    print(f'  框架       PyTorch {torch.__version__}   '
          f'AMP {str(AMP_DTYPE).replace("torch.", "")}   '
          f'{"开启" if device.type == "cuda" else "关闭"}')
    cell = tuple(getattr(model, 'cell_layers', ()))
    layout = ' '.join(f'L{i}:{"复习" if i in cell else "普通"}' for i in range(len(model.layers)))
    tied = model.output.weight is model.embedding.embedd.weight
    print(f'  模型       {type(model).__module__}.{type(model).__name__}   '
          f'{len(model.layers)} 层 [{layout}]   d_model={d_model}   '
          f'heads={heads}(Q)/{getattr(model.layers[0], "kv_heads", heads)}(KV)   '
          f'参数 {n_param / 1e6:.2f} M   权重{"绑定" if tied else "不绑"}')
    print(f'  词表       {vocab_size:,}')
    n_val = min(len(val_loader), VAL_MAX_BATCHES) * val_loader.batch_size
    print(f'  数据       训练 {len(train_loader.dataset):,} 块 / '
          f'验证 {len(val_loader.dataset):,} 块（每 {LOG_EVERY} 批抽 {n_val:,} 块）   '
          f'块长 {block}')
    gd, gn = optimizer.param_groups[0], optimizer.param_groups[1]
    n_decay = sum(p.numel() for p in gd['params'])
    n_nodecay = sum(p.numel() for p in gn['params'])
    print(f'  优化器     AdamW   lr={gd["lr"]:.2e}   betas={gd["betas"]}')
    print(f'  权重衰减   衰减组 {n_decay / 1e6:.2f} M 个参数  '
          f'weight_decay={gd["weight_decay"]:.1e}   |   '
          f'不衰减组 {n_nodecay / 1e6:.2f} M 个  weight_decay=0（bias / LayerNorm）')
    print(f'  学习率     warmup {WARMUP_STEPS} 步  ->  余弦退火  '
          f'{LR:.1e} 一路降到 {MIN_LR:.1e}   共 {epochs * steps:,} 步')
    print(f'  停机       '
          + (f'验证集连续 {patients} 次没提升就早停'
             if EARLY_STOP else
             '不早停 —— 按 token 预算跑完，最后余弦退火把 LR 收到 MIN_LR，自然就跑不动了'))
    total_tok = epochs * steps * batch_size * block
    tok_str = (f'{total_tok / 1e9:,.2f} B' if total_tok >= 1e9
               else f'{total_tok / 1e6:,.1f} M')
    print(f'  训练       {epochs} 轮 x {steps:,} 批   共 {tok_str} token')
    print(f'  存档       每 {SAVE_EVERY} 批 -> {RUN_DIR}/')
    rule('=')


# ==================== 优化器分组 / 学习率 ====================
def build_param_groups(model, weight_decay):
    """把参数分成「衰减」和「不衰减」两组，而不是一股脑全加 weight_decay。

    为什么必须分：看本模型的 LayerNorm（CR_Transformer.py），它的可学习量只有
    一个 self.weight，形状 [512]，初始值全是 1，作用是「把每个通道乘一个系数」。
    weight_decay 的用意是把权重往 0 拽，可这个 1 被一路拽成 0.9、0.8……
    等于这一层的输出整体越来越小，是自己把表达能力掐掉，跟正则化没关系。
    bias 同理，它是平移量，拽向 0 也没有正则意义。

    判据用维度就够：
        ndim >= 2 —— Linear / Embedding 的 weight，形状 [out, in]  -> 进衰减组
        ndim <= 1 —— Linear 的 bias、LayerNorm 的 weight，形状 [n]   -> 不进
    （GPT-2 / nanoGPT 的通行做法。模型里那个类叫 LayerNorm，实际算的是 RMSNorm，
      没有 bias，只有那一个 [512] 的 weight。）
    """
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [
        {'params': decay,    'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]


def lr_factor(step, total_steps):
    """第 step 步（从 0 数）的学习率系数，乘在基准 lr 上。

    两段拼起来：
        前 WARMUP_STEPS 步         线性升温   0 -> 1
        之后到 total_steps         余弦退火   1 -> MIN_LR/LR

    余弦那段利用了 cos 曲线"两头平、中间陡"的形状：
        progress = 0     -> 系数 1.00        （接上升温终点，不跳变）
        progress = 0.5   -> 系数 0.55        （最陡的地方）
        progress = 1     -> 系数 MIN_LR/LR   （最后一步正好落到 MIN_LR）

    对比一下线性下降：10% 处余弦是 4.89e-4、线性是 4.55e-4；75% 处余弦 1.16e-4、
    线性 1.63e-4 —— 余弦前期降得慢（探索久）、后期降得狠（落位准）。
    """
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    if total_steps <= WARMUP_STEPS:          # 步数还没升温多，退化成常数，顺便防除零
        return MIN_LR / LR
    progress = (step - WARMUP_STEPS) / (total_steps - WARMUP_STEPS)
    # 续训时 gstep 可能超过 total_steps（比如调小了 epochs），夹住，
    # 否则 cos 会绕过 π 把 LR 又抬回去 —— 那是"越训越大"，很隐蔽。
    progress = min(max(progress, 0.0), 1.0)
    lr = MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))
    return lr / LR


def refresh_lr(optimizer, step, total_steps):
    """每步重算真正要用的学习率：lr = 基准 lr × 系数。

    ★ 为什么要分成 base_lr 和 lr 两个键：base_lr 是那个「峰值」，永远不动；
      真正生效的 lr 每步都由 lr_factor(gstep) 现算出来。这样一来 LR 就是**步号的
      纯函数** —— 跟"上一轮谁改过组里的 lr"完全无关，续训/重启/改配置都不会留下
      错位的状态。（换成余弦退火之前，这里还得防着 ReduceLROnPlateau 读 group['lr']
      再乘 factor 把升温结果覆盖掉，见 torch/optim/lr_scheduler.py 的 _reduce_lr。）
    """
    f = lr_factor(step, total_steps)
    for g in optimizer.param_groups:
        g['lr'] = g['base_lr'] * f


#训练模型
best_acc = 0.0
# ★★ 早停：默认关掉（2026-09-24）。
#
#   预训练和微调的配方不一样。早停是**微调**的工具，它防的是"训练集越训越熟、
#   验证集反而变差"，也就是过拟合。而上一轮实测 train_loss 3.01 vs val_loss 3.07，
#   间隔只有 0.06 —— 模型离"记住训练集"还差得远，零过拟合，早停的前提根本不成立。
#   结果是把一个 loss 还在降的模型掐死在 3 轮预算的 17.6% 处。
#
#   预训练应该按「token 预算」训完：让余弦退火在最后自然把 LR 收到 MIN_LR，
#   模型自己就"跑不动"了 —— 这才是这个场景下正确的停机方式。
EARLY_STOP = False
# 只有 EARLY_STOP = True 时才有意义。单位是「验证次数」，每 LOG_EVERY=200 批验一次，
# 所以 60 对应 12000 批。★ 这个数必须盖过 LR 调度器走完全程需要的次数，否则会在
# LR 还没降完的时候就开枪 —— 2026-09-19 那次 patients=20 而实际需要 24 次，
# 就是这么被误杀的（当时 LR 还有下降空间）。
patients = 60
model_wrong = 0
def train_model():
    # 终端输出同时写一份到 train.log。放在最前面，连数据加载阶段的报错都留档。
    sys.stdout = Tee(LOG_PATH)
    print(f'\n{"=" * 72}')
    print(f'  本次运行开始  {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'{"=" * 72}')

    #获取数据加载器
    train_loader = create_dataloader(train_data, batch_size=batch_size,
                                     shuffle=True, block_size=BLOCK_SIZE)
    # ★ 2026-11-22：shuffle 改成 True。
    #   原来 shuffle=False + VAL_MAX_BATCHES=20，意味着整个训练过程每 200 批
    #   量的永远是 val 集**最前面那 80 块**。实测那 80 块偏难：同一份权重下
    #   80 块 loss 2.584 / acc 46.94%，而完整 4223 块是 2.473 / 49.52%
    #   —— 差了 0.11 nats / 2.6 个百分点。
    #   改成 True 之后每次验证抽不同的块，期望值无偏（方差会大一点，但 LR
    #   不再依赖验证集做决定，只用来观察，所以无偏比稳定更重要）。
    val_loader = create_val_dataloader(val_data, batch_size=batch_size,
                                       shuffle=True, block_size=BLOCK_SIZE)
    # 定义模型
    model = build_model()
    # model.gradient_checkpointing_enable()

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(build_param_groups(model, WEIGHT_DECAY), lr=LR)
    for g in optimizer.param_groups:
        # 基准 lr = 余弦退火的峰值，全程不动。真正生效的 lr 每步现算（见 refresh_lr）。
        # 这样 LR 就是 gstep 的纯函数，不依赖任何需要存档的状态。
        g['base_lr'] = LR

    block = train_loader.dataset.block_size
    steps = len(train_loader)
    total_steps = epochs * steps       # 余弦退火的总步数。gstep 的取值范围是
                                       # 0 .. total_steps-1，所以最后一步正好落到 MIN_LR
    tok_per_step = batch_size * block

    # ========== 有存档就从存档接着跑 ==========
    global best_acc, model_wrong
    start_epoch, start_batch, slot = 0, 0, -1
    ckpt = load_checkpoint(model)
    path = None
    if ckpt is not None:
        path, c = ckpt
        model.load_state_dict(c['model'])
        optimizer.load_state_dict(c['optimizer'])
        # torch 的 load_state_dict 是拿存档里的 param_group 整个覆盖当前的
        # （专门去 optimizer.py 看过），base_lr 不在 torch 的标准键里，
        # 老存档没存过它，覆盖完就没了 —— 这里补回来，缺了就退回当前 lr。
        for g in optimizer.param_groups:
            # ★ 强制写成 LR，不用 setdefault。LR 现在是 gstep 的纯函数，基准值永远
            #   等于配置里的 LR。而老存档里存过一个被 ReduceLROnPlateau 一路砍到
            #   1e-4 的 base_lr —— 沿用那个值的话，余弦退火的整个峰值会被悄悄改小
            #   5 倍，而且不报任何错。
            g['base_lr'] = LR
        # 不再 load scheduler 状态：换成余弦退火之后没有调度器对象了。
        # 万一读到老存档（里面有 'scheduler' 键），忽略掉即可。
        scaler.load_state_dict(c['scaler'])
        best_acc    = c['best_acc']
        model_wrong = c['model_wrong']
        slot        = c['ckpt_slot']
        start_epoch = c['epoch']
        start_batch = c['batch_idx'] + 1        # 下一批才是没跑过的

    print_run_header(model, train_loader, val_loader, optimizer)
    if ckpt is not None:
        print(f'  续训       从 {os.path.basename(path)} 恢复'
              f'（存于 {c.get("saved_at", "未知")}），第 {start_epoch + 1} 轮第 {start_batch + 1} 批起')
        print(f'              best_acc={best_acc:.4f}   model_wrong={model_wrong}   '
              f'loss_scale={scaler.get_scale():.0f}')
    else:
        print('  续训       没有找到存档，从头开始训练')
    rule('=')

    if start_epoch >= epochs:
        print(f'  存档已经跑完第 {start_epoch} 轮，而 epochs={epochs} 没有新的一轮要跑，退出。')
        print(f'  想接着训就调大 epochs；想重头来就删掉 {RUN_DIR} 整个文件夹。')
        rule('=')
        return

    t_start = time.time()      # 本次进程的起点，用来算「已用 / 剩余」
    done_batches = 0           # 本次进程实际跑过的批数
    causal_mask = None         # 因果 mask 每个 batch 都一样，算一次缓存住

    # 训练循环
    for epoch in range(start_epoch, epochs):
        print(f'第 {epoch + 1}/{epochs} 轮')
        print_table_header()
        loss_item, interval = 0.0, 0
        model.train()
        bar = tqdm(enumerate(train_loader), total=steps,
                   desc='  训练', unit='批', leave=False, ncols=100)
        for batch_idx, (data, target) in bar:
            # 续训时跳过已经跑过的批（shuffle 的乱序每轮本来就不同，跳过前 N 批即可）
            if epoch == start_epoch and batch_idx < start_batch:
                continue
            x, y = data.to(device), target.to(device)
            # 绝对步号：epoch 和 batch_idx 本身就是绝对位置，所以跨轮、跨续训都连续
            gstep = epoch * steps + batch_idx
            refresh_lr(optimizer, gstep, total_steps)
            if causal_mask is None or causal_mask.size(0) != x.size(1):
                causal_mask = create_mask(x)

            # 前向传播
            with torch.amp.autocast(device.type, dtype=AMP_DTYPE):
                output, _ = model(x, mask=causal_mask)
                loss = criterion(output.view(-1, vocab_size), y.view(-1))

            # ========== 熔断：loss 一旦变成 nan/inf，立刻停手 ==========
            # 这一步之后模型再也回不来了：nan 的 loss -> nan 的梯度 -> nan 的参数
            # -> 下一批还是 nan，是个死循环。继续跑只是纯烧 GPU，不会自愈。
            # 2026-09-16 那次从第 ~2400 批发散，一路跑到 6000 批才被人看见，
            # 中间三千多批全白跑，还把干净的存档覆盖掉了。宁可当场停。
            if not math.isfinite(loss.item()):
                print(f'\n  ✗ 熔断：loss = {loss.item()}，'
                      f'第 {epoch + 1} 轮第 {batch_idx + 1} 批（总步 {gstep}）。')
                print(f'    模型已发散，继续跑不会自愈，就此停住。')
                print(f'    最后一个干净存档在 model/ 下，不会被这次的 nan 覆盖。')
                return

            # 反向传播
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            loss_item += loss.item()
            interval += 1
            done_batches += 1
            bar.set_postfix(loss=f'{loss_item / interval:.4f}')

            # ========== 每 LOG_EVERY 批：打一行日志 + 跑一次验证集 ==========
            if (batch_idx + 1) % LOG_EVERY == 0:
                val_loss_sum, val_batches, val_correct, val_tokens = 0.0, 0, 0, 0
                model.eval()
                with torch.no_grad():
                    for val_x, val_y in val_loader:
                        if val_batches >= VAL_MAX_BATCHES:
                            break
                        val_x, val_y = val_x.to(device), val_y.to(device)
                        out, _ = model(val_x, mask=create_mask(val_x))
                        val_loss_sum += criterion(out.view(-1, vocab_size), val_y.view(-1)).item()
                        val_batches += 1
                        val_tokens += val_y.numel()
                        val_correct += (out.argmax(-1) == val_y).sum().item()
                model.train()

                val_loss = val_loss_sum / max(val_batches, 1)
                val_acc = val_correct / max(val_tokens, 1)
                # ★ LR 不在这里动。它现在是 gstep 的纯函数，每个训练步的开头由
                #   refresh_lr 现算（见文件开头 LR 配置处的长注释）。验证集只负责
                #   报告，不参与任何"决定 LR"的环节 —— 这正是换掉 ReduceLROnPlateau
                #   的原因：验证 loss 的噪声不该有权力改学习率。

                # 早停计数：只更计数，参数留到下面定期存档时一起写
                # ★ 这里刻意用「严格大于」，打平也算没提升 —— 别改成 >=。
                #   val_acc 是量化的，分辨率 = 1/val_tokens ≈ 5e-5；模型跑平之后很容易
                #   连续多次吐出同一个数。改成 >= 的话计数器会被无限清零，早停永远不触发。
                #   「长期打平」本来就该判为收敛，所以这个行为是对的。
                if val_acc > best_acc:
                    best_acc, model_wrong = val_acc, 0
                else:
                    model_wrong += 1

                elapsed = time.time() - t_start
                speed = done_batches * tok_per_step / max(elapsed, 1e-9)
                remain = (steps - batch_idx - 1) + (epochs - epoch - 1) * steps
                eta = remain * elapsed / max(done_batches, 1)
                print_log_row(epoch, batch_idx, steps, loss_item / max(interval, 1),
                              optimizer.param_groups[0]['lr'], val_loss, val_acc,
                              best_acc, speed, elapsed, eta)
                loss_item, interval = 0.0, 0

                if EARLY_STOP and model_wrong >= patients:
                    print(f'  提前终止   验证集连续 {model_wrong} 次没有提升（patients={patients}），'
                          f'停在 {epoch + 1} 轮第 {batch_idx + 1} 批')
                    return

            # ========== 每 SAVE_EVERY 批存一次档 ==========
            if (batch_idx + 1) % SAVE_EVERY == 0:
                next_slot = (slot + 1) % 2   # 首次 -1 -> 0，之后 0 <-> 1 交替
                # 只有真的写成功了才轮到下一个槽位，否则 A/B 两个干净档会被
                # 同一批垃圾同时冲掉（存档函数内部会拦下 nan，见 save_checkpoint）
                if save_checkpoint(CKPT_PATHS[next_slot], next_slot, model,
                                   optimizer, scaler, epoch, batch_idx,
                                   best_acc, model_wrong):
                    slot = next_slot
                    # 参数另外存一份：推理只要加载约 360MB，不用拖上 AdamW 那两个动量（约 720MB）
                    # ★ 这份只是给推理用的副本，A/B 检查点才是真正的工作现场。
                    #   它写失败（Windows 文件锁）不该让几十天的训练陪葬 —— 记一笔，继续跑。
                    try:
                        atomic_save(model.state_dict(), MODEL_PATH)
                    except Exception as e:
                        print(f'  ⚠ 参数副本 {os.path.basename(MODEL_PATH)} 写失败（{e}），'
                              f'但检查点 {os.path.basename(CKPT_PATHS[slot])} 已保存，继续训练')
                    print(f'  存档       [{slot}] {os.path.basename(CKPT_PATHS[slot])}   '
                          f'第 {epoch + 1} 轮第 {batch_idx + 1} 批   best_acc={best_acc:.4f}')

    rule('=')
    print(f'  训练结束   本次共 {done_batches:,} 批，用时 {hms(time.time() - t_start)}')
    print(f'  参数存档   {MODEL_PATH}')
    rule('=')


# 测试模型
def test_model():
    # 加载数据加载器
    test_loader = create_test_dataloader(test_data, batch_size=batch_size,
                                         shuffle=False, block_size=BLOCK_SIZE)

    # 加载模型
    model = build_model()
    load_params(model)
    model.eval()

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    #定义参数
    loss_item = 0.0    #记录每一批的平均损失
    batch_num = 0      #记录批次数量
    acc_item = 0       #记录每一批的准确率分子
    tokens_len = 0     #记录总词数

    # 测试
    with torch.no_grad():
        for i, (data, target) in enumerate(test_loader):
            # 将数据和目标移动到GPU
            test_x, test_y = data.to(device), target.to(device)
            #创建mask
            mask = create_mask(test_x)
            # 前向传播
            output, _ = model(test_x, mask = mask)
            # 计算损失
            loss = criterion(output.view(-1, vocab_size), test_y.view(-1))

            # 累加损失
            loss_item += loss.item()
            batch_num += 1
            # 累加准确率分子
            acc_item += (output.argmax(-1) == test_y).sum().item()
            tokens_len += test_y.numel()

    print(f'测试集平均损失: {loss_item / batch_num:.4f}, 测试集准确率: {acc_item / tokens_len:.4f}')

#调用模型
def call_model():
    # 加载模型
    model = build_model()
    load_params(model)
    model.eval()

    #用户输入
    user_input = input("请输入要测试的文本：")

    # 编码用户输入
    user_input = my_tokenizer.encode(
                    user_input,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=32760
                )

    # 将用户输入转换为张量
    user_input = torch.LongTensor(user_input).unsqueeze(0).to(device)

    # kv_cache = None  # 初始化kv_cache为None，表示没有缓存
    pos_item = user_input.shape[1]      # 初始化pos为None，表示没有位置编码

    #创建列表，保存模型预测的token
    predicted_tokens = []

    # 前向传播
    with torch.no_grad():
        for idx,_ in enumerate(range(256)):
            #第一次前向传播不需要pos，由函数内根据用户输入长度seq_len自动计算
            if idx == 0:
                #创建掩码
                mask = create_mask(user_input)
                output, kv_cache = model(user_input,mask=mask)
                # ✅prefill之后立刻采样第一个token！！
                logit = output[:, -1, :]
                predicted_token = torch.argmax(logit, dim=-1, keepdim=True)  # [1,1]
            #idx!=0,需要手动创建pos
            else:
                pos = torch.LongTensor([pos_item]).to(device).unsqueeze(1)
                output, kv_cache = model(predicted_token, kv_cache_list=kv_cache, pos = pos )
                pos_item += 1

                # 从单步输出采样下一个token
                # logit = output[:, -1, :]
                # predicted_token = torch.argmax(logit, dim=-1, keepdim=True)

                # 改成带温度 + top_p采样
                logits = output[:, -1, :]   #[1,vocab_size]
                temperature = 0.7
                top_p = 0.9
                logits = logits / temperature  #[1,vocab_size]
                # top‑p核采样
                probs = torch.softmax(logits, dim=-1)  #[1,vocab_size]
                # 概率从大到小排序
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)    #[1,vocab_size]
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)    #[1,vocab_size]

                # 找到cumulative_probs里大于top_p的所有概率的索引，建立掩码
                mask = cumulative_probs > top_p  #[1,vocab_size],[False.....,True.....]

                #把掩码往右平移一位，以免第一个就大于top_p
                mask[:,1:] = mask[:,:-1].clone()
                mask[:,0] = False

                #回到排序好的概率列表上，把掩码对应的概率设为0
                sorted_probs[mask] = 0.0
                # 对排序好的概率列表进行归一化
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)  #[1,vocab_size]
                # 从排序好的概率列表中采样
                predicted_token = torch.multinomial(sorted_probs, num_samples=1)
                #映射回原始token
                predicted_token = torch.gather(sorted_indices, dim=-1, index=predicted_token)

            #如果模型预测到结束符，则停止生成
            if predicted_token.item() == my_tokenizer.eos_token_id:
                break

            # print(my_tokenizer.decode(predicted_token.item()))

            #将模型预测的token加入列表
            predicted_tokens.append(predicted_token.item())

    # print(predicted_tokens)

    #解码模型预测的token
    decoded_output = my_tokenizer.decode(predicted_tokens)

    # 输出结果
    for i in decoded_output:
        print(i, end='')

    # print(decoded_output)


if __name__ == '__main__':
    # ⚠ 这里是「跑哪个」的总开关，每次只能开一个。
    #   存档还不存在时 call_model() 会直接 SystemExit（load_params 找不到 .pth），
    #   所以第一次跑必须先是 train_model()。
    # 训练模型
    train_model()
    # 测试模型
    #  test_model()
    # 调用模型（推理演示，要等训练存过参数才能用）
    # call_model()
    #测试mask
    # test_q = torch.randn(1, 4)
    # mask = create_mask(test_q)
    # print(mask)
    # print(1-mask)
    # print((1-mask)*-1e9)
    # pos = torch.LongTensor([test_q.shape[1]])
    # print(pos)
    # print(len(pos))
    # pos = pos.unsqueeze(1)
    # print(pos)
    # print(pos.shape)
    # div = 10000.0 ** (-(torch.arange(0, 24, 2) / 24)).unsqueeze(0)
    # print(div.shape)
    # pos = torch.arange(0, 4).unsqueeze(1)
    # print(pos.shape)
    # d_p = pos * div
    # print(d_p.shape)








