import math

import torch
import torch.nn as nn
import copy





#todo:定义克隆方法
def clone(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def doc_reset(input_ids, eos_id):
    """标出「每篇文档的第一个 token」落在哪个位置。形状 [batch_size, seq_len]，bool。

    约定：reset[b, t] == True 表示位置 t 的细胞状态要清零重来，不继承前一个位置。
    判断规则只有一条 —— **前一个 token 是 EOS 就算新文档开始**，另外位置 0 也算
    （一段的开头，本来就没有上文可继承）。

    例（EOS=9）：
        input_ids = [3, 4, 9, 7, 8]
        reset     = [T, F, F, T, F]
        位置        0  1  2  3  4
                          ↑     ↑
                    位置0天然是开头   位置3前面是EOS，是一篇新文档的开头
        位置4前面是 7 不是 EOS，所以还是同一篇，不复位

    注意：这个函数只对「整段前向（prefill）」成立。自回归单步 decode 时输入只有
    1 个 token，光看它自己判断不出前面是不是 EOS，那种情况得由调用方显式传 reset。
    """
    b, l = input_ids.shape
    reset = torch.zeros(b, l, dtype=torch.bool, device=input_ids.device)
    reset[:, 0] = True
    if l > 1:
        reset[:, 1:] = input_ids[:, :-1] == eos_id
    return reset


#todo:定义词嵌入层
class Embeddings(nn.Module):
    #初始化函数
    def __init__(self, d_model, vocab):
        """
        :param d_model: 模型的维度
        :param vocab: 词典的大小
        """
        # 调用父类的初始化函数
        super(Embeddings, self).__init__()
        # 定义词嵌入层
        self.embedd = nn.Embedding(vocab, d_model)
        self.d_model = d_model
    #前向传播函数
    def forward(self, input):
        """

        :param input: 输入二维张量
        :return: 输出三维张量
        """
        return self.embedd(input) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))

#todo：定义Rope位置编码
class Rope(nn.Module):
    #初始化函数
    def __init__(self,d_model,heads):

        # 调用父类的初始化函数
        super(Rope, self).__init__()
        d_k = d_model // heads
        # 定义向量位置编码
        div = 10000.0 ** (-(torch.arange(0, d_k, 2) / d_k)).unsqueeze(0)
        self.register_buffer("div", div)  # 注册buffer，跟随设备移动

    #前向传播函数
    def forward(self, input ,pos=None):
        """

        :param input: 输入Q或者K，形状为 [batch_size,heads,seq_len,d_k]
        :return:
        """
        batch_size, heads, seq_len, d_k = input.shape
        div = self.div
        # 定义token位置编码
        if pos is None: #prefill阶段
            pos = torch.arange(0, seq_len, device=input.device).unsqueeze(1)
        else: #自回归阶段，约束pos的形状为[seq_len,1]
            if len(pos.shape) == 1:
                pos=pos.unsqueeze(1)

        pos_div = pos * div
        # 计算pos的sin值
        pos_sin = torch.sin(pos_div).unsqueeze(0).unsqueeze(0)
        # 计算pos的cos值
        pos_cos = torch.cos(pos_div).unsqueeze(0).unsqueeze(0)
        #修改input的形状
        c = input.view(batch_size, heads, seq_len, d_k//2, 2)
        #取出c最后一个维度里的第一个值
        c_01 = c[:,:,:,:,0]
        #取出c最后一个维度里的第二个值
        c_02 = c[:,:,:,:,1]
        #旋转c_01和c_02
        put_c01 = c_01 * pos_cos - c_02 * pos_sin
        put_c02 = c_02 * pos_sin + c_01 * pos_cos
        #合并put_c01和put_c02
        c_new = torch.stack([put_c01, put_c02] , dim=-1)
        #修改c的形状
        c_new = c_new.view(batch_size, heads, seq_len, d_k)

        return c_new

#todo:定义LayerNorm层--RMSnorm
class LayerNorm(nn.Module):
    #初始化函数
    def __init__(self, d_model, epsilon=1e-6):
        """
        :param d_model: 模型的维度
        :param epsilon: 避零小数
        """
        super(LayerNorm, self).__init__()
        #私有变量
        self.d_model = d_model
        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(d_model))
    #前向传播函数
    def forward(self, input):
        #每个x算平方
        x_sq = input ** 2
        #最后一维求平均
        x_sq_mean = torch.mean(x_sq, dim=-1, keepdim=True)
        #开平方
        rms =  torch.sqrt(x_sq_mean + self.epsilon)
        #除以rms
        x = input / rms
        x = self.weight * x
        return x

"""
循环复习注意力层：
    对于输入维度要求为[batch_size,seq_len,d_model]，经过QKV线性变换后，输出维度为[batch_size,seq_len,d_model]
    普通QK注意力是并行算的：原序列seq_len个tokens，每个token同时和全序列所有tokens打分，
    一次性算出"更关注哪些tokens"。不同于人类阅读，对于tokens是依据时序序列的，
    所以人类阅读是串行的——一个词一个词往后看，并且在脑子里"复习"前面读过的内容。

    循环复习注意力层就是按seq_len的时间步串行推进两个细胞状态，复习前面所有时间步：
        cell_k = gate_k * cell_k + (1 - gate_k) * k_i     （复习"前面有哪些key"，决定之后看哪里）
        cell_v = gate_v * cell_v + (1 - gate_v) * v_i     （复习"前面有什么内容"，决定之后读出什么）
    再把复习结果加回当前时间步：
        K_enhanced_i = k_i + swigelu(cell_k)
        V_enhanced_i = v_i + swigelu(cell_v)
    遍历完整条序列之后，再用增强后的K/V做正常的注意力点积。

    门控是凸组合形式：gate落在(0,1)，表示"旧状态保留多少"，(1-gate)就是"当前信息写入多少"，
    所以细胞状态的量级始终有界，不会随序列变长而爆炸。

    注意一：★ 上面那句"量级始终有界"，只在递推是**纯线性**时才成立 ——
    swigelu 绝不能写在循环里（2026-09-16 实测踩过这个坑）。
    一旦在循环里就地套上 swigelu，它内部有两个 Linear，递推就变成
            |cell_t| ≤ ρ·|cell_{t-1}| + c        （ρ = ‖W2‖·‖W1‖，由训练自己学出来）
    跑 l 步就是 ρ^l：ρ=1.05 时 256 步放大 2.6e5，直接撑爆 fp16 上限 65504，
    cell 变成 inf，再被下面 RMS_K 算成 inf/inf = NaN，整个模型当场变 nan。
    正确写法是让 swigelu 只作用在"读出"上（见循环里 K_list.append 那一行）：
    它的输出不回灌进状态，所以放大量级只影响当前这一步的读出，不会逐步累积，
    后面 RMS_K 再归一化掉。这样整个 MLP 的表达能力一点没少。

    注意二：swigelu 挪到读出侧之后，状态递推恢复成纯线性，
    于是《循环复习注意力_AB版原理.md》里那套"两个cumsum / 一次scan"的并行化**重新成立**。

    注意三：gate只由当前时间步的k_i / v_i算出来，不看历史状态——这一点是"能不能并行化"的关键前提。
    （注意一要求"递推是线性的"、注意三要求"gate不依赖状态"，这两条是并行化的两个必要条件，缺一不可。）
"""


#循环复习注意力层
#todo:定义注意层
class MultiAttention(nn.Module):
    #初始化函数
    def __init__(self, d_model, heads=8, dropout=0.1, use_cell=True, kv_heads=None):
        """
        :param d_model: 模型的维度
        :param heads: Q 的头数（也决定输出的头数）
        :param dropout: dropout概率
        :param use_cell: True = 循环复习注意力（串行推进细胞状态）
                         False = 普通 QKV 注意力（没有细胞状态，就是标准自注意力）
        :param kv_heads: K/V 的头数。None = 和 heads 一样（标准 MHA，老行为）。
                         传 4（heads=8）就是 GQA：每 2 个 Q 头共用 1 组 K/V。

        ★ GQA 的正确改法不是「把 heads 从 8 改成 4」——那样 d_k = d_model//heads
          会从 64 变成 128，Rope、RMSNorm、细胞状态的形状全跟着变。
          正确做法是 Q 保持 heads 个头、K/V 各 kv_heads 个头，**d_k 两边都是
          d_model // heads = 64**，算 score 之前把 K/V 沿头维复制 heads/kv_heads 份。
          这样 d_k 不变，下面 Rope / RMS_* / 细胞状态一行都不用动。
        """
        # 调用父类的初始化函数
        super(MultiAttention, self).__init__()
        # 私有变量
        self.d_model = d_model
        self.heads = heads
        #没传就退化成标准多头注意力
        self.kv_heads = heads if kv_heads is None else kv_heads
        assert heads % self.kv_heads == 0, \
            f"heads({heads}) 必须能被 kv_heads({self.kv_heads}) 整除，否则没法分组共享"
        self.dropout = dropout
        #★ d_k 只由 Q 的头数决定，K/V 每个头也是 d_k 维，两边才对得上
        self.d_k = d_model // heads
        self.kv_dim = self.kv_heads * self.d_k
        self.use_cell = use_cell
        # 定义QKV线性层
        # W_Q 出 heads*d_k = d_model；W_K/W_V 出 kv_heads*d_k，比 W_Q 窄
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, self.kv_dim)
        self.W_V = nn.Linear(d_model, self.kv_dim)
        self.W_O = nn.Linear(d_model, d_model)  # 输出线性层
        # 定义dropout
        self.dropout = nn.Dropout(dropout)
        #定义Rope
        self.Rope = Rope(d_model, heads)

        #定义RMSnorm
        self.RMS_Q = LayerNorm(self.d_k)
        self.RMS_K = LayerNorm(self.d_k)
        self.RMS_V = LayerNorm(self.d_k)

        # ---- 下面这些只有带细胞状态的层才需要 ----
        # 普通注意力层不建这些参数，state_dict 里也就不会有它们
        if use_cell:
            #定义两个门控线性层--分别控制k/v细胞状态的"复习强度"
            self.gate_k = nn.Linear(self.d_k, self.d_k)
            self.gate_v = nn.Linear(self.d_k, self.d_k)
            #定义细胞状态的变换--swigelu：lin1 -> gelu -> lin2
            self.swigelu_gelu = nn.GELU()
            self.swigelu_lin1 = nn.Linear(self.d_k, self.d_k)
            self.swigelu_lin2 = nn.Linear(self.d_k, self.d_k)

    #todo:细胞状态的变换
    def swigelu(self, input):
        """
        :param input: 形状 [batch_size,heads,1,d_k]
        :return: 同形状
        """
        x = self.swigelu_lin1(input)
        x = self.swigelu_gelu(x)
        x = self.swigelu_lin2(x)

        return x

    #todo:GQA 分组共享--把 K/V 的头数从 kv_heads 复制到 heads
    def _expand_kv(self, x):
        """
        :param x: K 或 V，形状 [batch_size,kv_heads,seq_len,d_k]
        :return: 形状 [batch_size,heads,seq_len,d_k]

        ★ 必须用 repeat_interleave，不能用 repeat：
            repeat_interleave(2) -> [kv0,kv0,kv1,kv1,kv2,kv2,kv3,kv3]  下标 i//2  ✅
            repeat(1,2,1,1)      -> [kv0,kv1,kv2,kv3,kv0,kv1,kv2,kv3]  下标 i%4  ❌
          GQA 的语义是「第 i 个 Q 头用第 i//g 组 K/V」，所以只能是前者。
          用 repeat 会变成第 i 个 Q 头配第 i%g 组，等价于把 K/V 的顺序打乱，
          模型照样能训，但学到的东西和 GQA 无关——这种错不会报错，只会悄悄变差。
        """
        if self.kv_heads == self.heads:
            return x
        return x.repeat_interleave(self.heads // self.kv_heads, dim=1)

    #前向传播函数
    def forward(self, Q, K, V, mask=None,kv_cache=None,pos=None,reset=None):
        """

        :param Q:   输入形状 [batch_size,seq_len,d_model]
        :param K:
        :param V:
        :param mask: 因果掩码，形状 [seq_len,seq_len]，1表示可见，0表示屏蔽；自回归单步decode时不用传
        :param kv_cache: 自回归阶段的缓存 [K_enhanced,V_enhanced,cell_k,cell_v]；prefill阶段为None
        :param pos: 自回归阶段当前token的绝对位置，形状 [seq_len,1]；prefill阶段为None
        :param reset: 文档边界标志，形状 [batch_size,seq_len] 的 bool。
                      reset[b,t]==True 表示位置 t 的细胞状态要清零 —— 一个块里塞了
                      好几篇文档时，后面的文档不该继承前面文档的复习结果。
                      None 表示不复位（老行为）。
        :return: 输出 [batch_size,seq_len,d_model] 和新的 kv_cache
        """

        b, l, d = Q.shape
        #判断d_model能否整除heads
        assert d % self.heads == 0, "d_model must be divisible by heads"
        #计算QKV--[batch_size,seq_len,d_model]
        Q ,K ,V= self.W_Q(Q),self.W_K(K),self.W_V(V)
        #展开多头--[batch_size,heads,seq_len,d_k]
        #★ K/V 用 kv_heads：GQA 下比 Q 少，每个头仍然是 d_k 维
        Q = Q.view(b,l,self.heads,self.d_k).transpose(1,2)
        Q = self.RMS_Q(Q)
        K = K.view(b,l,self.kv_heads,self.d_k).transpose(1,2)
        K = self.RMS_K(K)
        V = V.view(b,l,self.kv_heads,self.d_k).transpose(1,2)
        V = self.RMS_V(V)
        #QK位置编码
        Q = self.Rope(Q,pos)
        # K = self.Rope(K,pos)

        # ========== 普通注意力层：没有细胞状态，K/V 直接用 ==========
        #这一支就是标准的多头自注意力，跳过整个串行循环
        if not self.use_cell:
            #自回归单步decode：把历史的 K/V 接上，否则这一步只能看见它自己
            if kv_cache is None:
                K_all, V_all = K, V
            else:
                K_old, V_old = kv_cache
                K_all = torch.cat([K_old, K], dim=2)
                V_all = torch.cat([V_old, V], dim=2)
            #★ GQA：只在算 score 这一步把 K/V 复制到 heads 个头。
            #  缓存里存的是没复制过的（kv_heads 个头），这样 KV cache 也小一半。
            K_rep = self._expand_kv(K_all)
            V_rep = self._expand_kv(V_all)
            score = torch.matmul(Q, K_rep.transpose(-1, -2)) / math.sqrt(self.d_k)
            if mask is not None:
                score = score.masked_fill(mask == 0, torch.finfo(score.dtype).min)
            score = torch.softmax(score, dim=-1)
            V_get = torch.matmul(score, V_rep)
            V_get = V_get.transpose(1, 2).contiguous().view(b, l, d)
            #没有细胞状态，缓存的就是裸的 K/V（未展开，kv_heads 个头）
            return self.dropout(self.W_O(V_get)), (K_all, V_all)

        # ========== 循环复习注意力层：串行推进细胞状态 ==========
        #取出细胞状态，或者初始化
        if kv_cache is None:
            #prefill阶段：细胞状态全零初始化
            #形状必须是[batch_size,heads,1,d_k]，才能和当前时间步的k_i / v_i逐元素对应上
            #★ 注意：GQA 下细胞状态跟着变成 kv_heads 个头，总宽度从 heads*d_k(=512)
            #  降到 kv_heads*d_k(=256)。也就是说「复习机制」的容量被砍了一半，
            #  不只是 K/V 投影变小 —— 想验证 GQA 对复习机制本身的影响，这是变量之一。
            cell_k = torch.zeros(b, self.kv_heads, 1, self.d_k, device=Q.device)
            cell_v = torch.zeros(b, self.kv_heads, 1, self.d_k, device=Q.device)
            #保存已经复习好的K/V
            K_list, V_list = [], []
        else:
            #自回归阶段：接上前面所有时间步的细胞状态和复习结果
            #（历史位置的K_enhanced/V_enhanced只依赖它之前的时间步，追加新token不会改变它们，所以可以缓存）
            K_old, V_old, cell_k, cell_v = kv_cache
            K_list, V_list = [K_old], [V_old]

        #循环遍历seq_len,创建循环注意力机制：串行地推进两个细胞状态
        for i in range(l):
            #取出当前时间步的key和value--[batch_size,heads,1,d_k]
            k_i = K[:, :, i:i + 1, :]
            v_i = V[:, :, i:i + 1, :]
            #★ 文档边界复位：位置 i 要是某篇新文档的开头，先把上一段文档残留的
            #  细胞状态乘 0 抹掉。这一步必须在下面"写入当前token"之前 ——
            #  顺序反了就成了"先写入再抹掉"，当前 token 自己的信息也一起丢了。
            if reset is not None:
                keep = (~reset[:, i]).view(b, 1, 1, 1)   # [b,1,1,1] 广播到 [b,heads,1,d_k]
                cell_k = cell_k * keep
                cell_v = cell_v * keep
            #计算当前时间步的两个门--sigmoid后落在(0,1)，表示"旧状态保留多少"
            gate_k = torch.sigmoid(self.gate_k(k_i))
            gate_v = torch.sigmoid(self.gate_v(v_i))
            #更新细胞状态--凸组合：旧状态遗忘一部分，当前信息写入一部分
            #★ 这里必须是纯线性递推，绝不能在循环里就地套 swigelu！
            #  gate∈(0,1) 且权重和为 1，所以状态是历史 k 的凸组合，
            #  数学上恒有 |cell_t| ≤ max(|cell_{t-1}|, |k_t|)，不可能爆炸。
            #  一旦套上带 Linear 的非线性，这个界就没了，变成 |cell_t| ≤ ρ·|cell_{t-1}| + c，
            #  跑 l 步就是 ρ^l —— 见类文档"注意一"，2026-09-16 就是这么炸的。
            cell_k = gate_k * cell_k + (1 - gate_k) * k_i
            cell_v = gate_v * cell_v + (1 - gate_v) * v_i
            #非线性只在"读出"时用：swigelu 的结果不回灌进状态，放大量级不会逐步累积，
            #后面 RMS_K 会归一化掉。表达能力和原来一样是完整的 MLP。
            #（顺带：递推保持线性之后，《循环复习注意力_AB版原理.md》两次 cumsum 的并行化重新成立）
            K_list.append(k_i + self.swigelu(cell_k))
            V_list.append(v_i + self.swigelu(cell_v))
        #循环结束，拼接成完整序列并归一化--[batch_size,heads,seq_len_all,d_k]
        #这里再归一化一次，是为了让"增强后的key/value"量级稳定，注意力打分尺度才正常
        K_enhanced = self.RMS_K(torch.cat(K_list, dim=2))
        V_enhanced = self.RMS_V(torch.cat(V_list, dim=2))

        #循环遍历结束，使用K_enhanced做QKV复习，原始K保留不变
        #★ GQA：展开到 heads 个头，这样 Q(8头) 和 K(8头) 才对得上
        K_rep = self._expand_kv(K_enhanced)
        V_rep = self._expand_kv(V_enhanced)
        #score--[batch_size,heads,seq_len,seq_len_all]
        score = torch.matmul(Q, K_rep.transpose(-1, -2)) / math.sqrt(self.d_k)
        #因果掩码：自回归单步decode时Q长度为1、K是全部历史，本来就不需要掩码
        if mask is not None:
            # ⚠ 不能用 -1e9：AMP 下 score 是 float16，能表示的最小值只有 -65504，
            #   写 -1e9 会直接 overflow 报错。按当前 dtype 取最小可表示值才安全，
            #   softmax 里这个位置照样是 0。
            score = score.masked_fill(mask == 0, torch.finfo(score.dtype).min)
        score = torch.softmax(score, dim=-1)
        #加权求和--[batch_size,heads,seq_len,d_k]
        V_get = torch.matmul(score, V_rep)
        V_get = V_get.transpose(1, 2).contiguous().view(b, l, d)
        #保存缓存，供自回归阶段使用（K/V 存未展开的，GQA 下只有 kv_heads 个头）
        kv_cache = [K_enhanced, V_enhanced, cell_k, cell_v]

        #输出线性层
        return self.dropout(self.W_O(V_get)), kv_cache

#todo:定义前馈网络层（SwiGLU）
class FeedForward(nn.Module):
    """SwiGLU 前馈层（Shazeer 2020,《GLU Variants Improve Transformer》）。

        out = W_down( SiLU(W_gate(x)) * W_up(x) )

    ★ 和普通 MLP 的本质区别是那个 **`*`（逐元素相乘）**，不是激活函数换了。
      普通 MLP：  h = φ(W₁x)，然后 y = W₂h
                  —— φ 是个固定的逐元素非线性，没有任何一路能"控制"另一路
      SwiGLU：    h = φ(W_gate x) ⊙ (W_up x)
                  —— W_gate 那一路当**门**，逐元素决定 W_up 那一路的每个通道
                     放行多少。有效权重矩阵变成输入的函数。

    ★ 为什么用 SiLU 而不是 sigmoid 当门：
      sigmoid 值域 (0,1)，只能"关小"；SiLU 上无界，SiLU(8)≈7.997，
      所以它既能关也能**放大**，是"可学习的增益"而不是单纯的水阀。

    参数（d_model=512, d_ff=2048，含 bias，实测 sum(p.numel())）：
      SwiGLU  : W_gate 512x2048 + W_up 512x2048 + W_down 2048x512
                = 3,145,728 权重 + 4,608 bias = **3,150,336 (3.150 M)**
      原来的   : W_1 512x1024 + W_2 1024x2048 + W_3 2048x512
                = 3,670,016 权重 + 3,584 bias = 3,673,600 (3.674 M)
      —— 换成 SwiGLU 反而**少** 523,264 (0.52 M)/层，表达力还更强（多了乘性交互）。

    想把参数量压到和标准 4x MLP 持平，就传 d_ff=1365（即 round(8/3*d_model)，
    LLaMA 的取法），那样是 2.097 M/层。
    """

    #初始化函数
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        """

        :param d_model: 输入/输出维度
        :param d_ff: 中间（门/值分支）的宽度
        :param dropout:
        """
        super(FeedForward, self).__init__()
        #私有变量
        self.d_model = d_model
        self.d_ff = d_ff

        # 定义线性层。注意是 3 个矩阵、两条【并行】分支，不是原来的串联三层
        self.W_gate = nn.Linear(d_model, d_ff)   # 当门的那一路
        self.W_up = nn.Linear(d_model, d_ff)     # 当值的那一路
        self.W_down = nn.Linear(d_ff, d_model)   # 降回 d_model
        # 定义dropout
        self.dropout = nn.Dropout(dropout)

        #门用的非线性，就是 SwiGLU 名字里的 Swi(sh)
        self.activation = nn.SiLU()

    #前向传播函数
    def forward(self, input):
        #门：哪条通道放行多少
        gate = self.activation(self.W_gate(input))
        #值：要放行过去的内容
        up = self.W_up(input)
        #逐元素相乘——门控就在这一行
        return self.dropout(self.W_down(gate * up))

"""
两条残差流：
    普通transformer只有一条残差流x，每一层x = x + 子层(LN(x))。
    这里把残差流扩成两条h0/h1：

    1.词嵌入之后复制成两条流，各做一次线性变换（branch0 / branch1）
    2.每个子层先按σ把两条流合并成一条m = (1-σ)·h0 + σ·h1，只用m去算注意力/前馈
      -- 注意力只在一条流上算，所以O(L^2)的开销不翻倍，多花的是写回的那几个线性层
    3.子层输出y再分别投影写回两条流：h0 = h0 + W0(y)，h1 = h1 + W1(y)
      -- 残差连接就在这两条流上，所以两条流各自累积、不会被合并抹平
    4.最后一层走完，用σ_out把两条流收窄回一条

    注意：第3步的"分别投影"不能省成"复制两份写回"。
    如果 h0' = h1' = y，那么下一层的 m = (1-σ)·y + σ·y = y，σ被完全消掉，
    两条流也永远相等，整个双分支就退化回单流了。
"""

#todo:定义单个解码器
class DecoderLayer(nn.Module):
    #初始化函数

    def __init__(self, d_model, heads, dropout=0.1, use_cell=True, kv_heads=None):
        """
        :param d_model: 模型的维度
        :param heads: Q 的头数
        :param dropout: dropout概率
        :param use_cell: 这一层的注意力要不要细胞状态（透传给 MultiAttention）
        :param kv_heads: K/V 的头数，None = 和 heads 一样（标准 MHA）
        """
        super(DecoderLayer, self).__init__()
        #私有变量
        self.d_model = d_model
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        self.dropout = dropout
        self.use_cell = use_cell
        #定义注意力层
        self.MA = MultiAttention(self.d_model, self.heads, self.dropout,
                                 use_cell=use_cell, kv_heads=self.kv_heads)
        #定义前馈网络层
        #d_ff=2048 保住原来的 4x 宽度；想省参数可以传 1365（见 FeedForward 文档）
        self.FF = FeedForward(self.d_model, d_ff=2048, dropout=self.dropout)
        #定义LayerNorm层
        self.LN01 = LayerNorm(self.d_model)
        self.LN02 = LayerNorm(self.d_model)
        #定义两条残差流各自的写回变换--合并后的输出靠它们分别写回各自的流，两条流才会分化
        self.W_attn0 = nn.Linear(d_model, d_model)
        self.W_attn1 = nn.Linear(d_model, d_model)
        self.W_ffn0 = nn.Linear(d_model, d_model)
        self.W_ffn1 = nn.Linear(d_model, d_model)
        #定义两个子层的合并系数σ--可学习标量，sigmoid(0)=0.5，一开始两条流混得均匀
        self.sigma_attn = nn.Parameter(torch.zeros(1))
        self.sigma_ffn = nn.Parameter(torch.zeros(1))
    #前向传播函数
    def forward(self, h0, h1, mask=None, kv_cache=None,pos=None,reset=None):
        """

        :param h0: 第一条残差流，形状 [batch_size,seq_len,d_model]
        :param h1: 第二条残差流，形状 [batch_size,seq_len,d_model]
        :param mask:
        :param kv_cache:
        :param pos:
        :return: 两条残差流和新的 kv_cache
        """
        #---------------------注意力子层---------------------
        #按σ把两条流合并成一条，只喂给注意力用
        sigma = torch.sigmoid(self.sigma_attn)
        m = (1 - sigma) * h0 + sigma * h1
        #经过LayerNorm层
        LN_out = self.LN01(m)
        #经过注意力层
        MA_out,kv_cache = self.MA(LN_out, LN_out, LN_out, mask, kv_cache, pos, reset)
        #把注意力的输出分别投影回两条流--残差连接就在这两条流上
        h0 = h0 + self.W_attn0(MA_out)
        h1 = h1 + self.W_attn1(MA_out)
        #---------------------前馈子层---------------------
        #重新合并一次
        sigma = torch.sigmoid(self.sigma_ffn)
        m = (1 - sigma) * h0 + sigma * h1
        #经过LayerNorm层
        LN_out = self.LN02(m)
        #经过前馈网络层
        FF_out = self.FF(LN_out)
        #同样分别写回两条流
        h0 = h0 + self.W_ffn0(FF_out)
        h1 = h1 + self.W_ffn1(FF_out)

        return h0, h1, kv_cache

#todo:定义decoder_only结构
class Decoders(nn.Module):
    #初始化函数
    def __init__(self, decoder_layer, d_model, vocab, dropout=0.1,
                 n_layers=6, cell_layers=None):
        """
        :param d_model: 模型的维度
        :param vocab: 词典的大小
        :param output_size: 输出的维度
        :param dropout: dropout概率
        :param n_layers: 堆几层
        :param cell_layers: 哪几层用循环复习注意力（带细胞状态），下标从 0 起。
                            None = 全部都用（老行为）。传 (0,) 就是「只有第一层复习，
                            后面的层是普通 QKV 注意力」。不在里面的层不建 gate/swigelu 参数。
        """

        super(Decoders, self).__init__()
        #没指定就全部用细胞状态
        if cell_layers is None:
            cell_layers = tuple(range(n_layers))
        self.n_layers = n_layers
        self.cell_layers = tuple(cell_layers)
        #逐层建。这里不用 clone 了：克隆出来的层长得一模一样，
        #而我们现在需要「有的层有细胞、有的层没有」，得一层一层单独造。
        heads = decoder_layer.heads
        #GQA 的 K/V 头数也从模板层读出来，逐层下发（模板层没传就是 None -> 标准 MHA）
        kv_heads = decoder_layer.kv_heads
        self.layers = nn.ModuleList(
            DecoderLayer(d_model, heads, dropout, use_cell=(i in self.cell_layers),
                         kv_heads=kv_heads)
            for i in range(n_layers)
        )
        #定义词嵌入层
        self.embedding = Embeddings(d_model, vocab)
        #定义两条残差流各自的入口投影--从词嵌入复制出两条流，各做一次线性变换
        self.branch0 = nn.Linear(d_model, d_model)
        self.branch1 = nn.Linear(d_model, d_model)
        #定义两条流的收窄系数σ--最后一层走完合并回一条流
        self.sigma_out = nn.Parameter(torch.zeros(1))
        #定义输出线性层
        self.output = nn.Linear(d_model, vocab)
        #定义LN
        self.ln = LayerNorm(d_model)
        #随机失活
        self.dropout = nn.Dropout(dropout)
        #文档分隔符。设成 tokenizer 的 eos_token_id 之后，前向就会自动在
        #EOS 边界复位细胞状态，调用方什么都不用传。None = 不复位（老行为）。
        self.eos_id = None
        #初始化权重。必须显式做，不能吃 PyTorch 的默认值：
        #  nn.Embedding 的默认初始化是 N(0, 1)（std=1），
        #  而 nn.Linear 的默认是 U(±1/√fan_in)（std≈0.025）。
        #  两者差 40 倍。又因为词嵌入输出前乘了 √d_model，
        #  std=1 会让 logit 的标准差变成 1×√512≈22.6，
        #  交叉熵就从 ln(V)≈11.9 被顶到 ≈ ln(V)+σ²/2 ≈ 100。
        #  统一拉成 GPT-2 的 N(0, 0.02) 之后，logit std≈0.45，loss≈12 回到正常起点。
        self.apply(self._init_weights)

    #权重初始化：线性层和词嵌入都拉成 N(0, 0.02)，偏置清零
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    #前向传播函数
    def forward(self, input, mask=None, kv_cache_list=None,pos=None,reset=None):
        """

        :param input: 输入形状 [batch_size,seq_len,d_model]，词嵌入的输出
        :param mask:
        :param kv_cache:
        :param pos:
        :param reset: 文档边界标志 [batch_size,seq_len] bool；不传就看 self.eos_id 自动算
        :return:
        """
        b, l = input.shape

        #文档边界复位：没显式传 reset，但设过 eos_id，就自动按 EOS 切文档。
        #两种情况分开处理：
        #  - prefill（整段前向）：input 就是完整 token 序列，能看出每个 EOS 在哪
        #  - 单步 decode：input 只有 1 个 token，光看它判断不了前面是不是 EOS，
        #    所以默认不复位（要复位得由调用方显式传 reset）
        if reset is None and self.eos_id is not None:
            if kv_cache_list is None:
                reset = doc_reset(input, self.eos_id)
            else:
                reset = torch.zeros(b, l, dtype=torch.bool, device=input.device)

        #词嵌入层计算--[batch_size,seq_len,d_model]
        x = self.embedding(input)
        #复制成两条残差流，各做一次线性变换
        h0 = self.branch0(x)
        h1 = self.branch1(x)
        new_kv_cache_list = []
        #经过解码器
        for idx,decoder in enumerate(self.layers):
            #获取kv_cache
            kv_cache = kv_cache_list[idx] if kv_cache_list is not None else None
            #每一层编码器计算--进出都是两条流
            h0, h1, kv_cache = decoder(h0, h1, mask, kv_cache, pos, reset)
            #保存新的kv_cache
            new_kv_cache_list.append(kv_cache)

        #两条流收窄回一条--[batch_size,seq_len,d_model]
        sigma = torch.sigmoid(self.sigma_out)
        x = (1 - sigma) * h0 + sigma * h1
        x = self.ln(x)
        x = self.dropout(x)
        x = self.output(x)

        return x, new_kv_cache_list

    #todo:自回归生成
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=128, temperature=0.7, top_p=0.9):
        """
        :param input_ids: 输入token，形状 [batch_size,seq_len]
        :param max_new_tokens: 最多生成多少个token
        :param temperature: 温度
        :param top_p: 核采样的阈值
        :return: 输入 + 生成结果，形状 [batch_size,seq_len+生成数]
        """
        self.eval()
        device = input_ids.device
        #prefill阶段：整段输入算一次，既拿到第一个新token的logits，也把每层的kv_cache攒下来
        mask = create_mask(input_ids)
        logits, kv_cache_list = self(input_ids, mask=mask)
        #下一个要生成的token在整段序列里的绝对位置
        pos_item = input_ids.shape[1]
        #保存结果
        output_ids = input_ids
        for step in range(max_new_tokens):
            #从最后一个位置的logits里采样出一个token
            next_token = self.sample(logits[:, -1, :], temperature, top_p)
            #拼接
            output_ids = torch.cat([output_ids, next_token], dim=1)
            #已经生成够了就不用再前向了
            if step == max_new_tokens - 1:
                break
            #构造当前token的绝对位置
            pos = torch.LongTensor([pos_item]).to(device).unsqueeze(1)
            #单步前向：只喂新token，前面所有时间步的复习结果都在kv_cache里
            logits, kv_cache_list = self(next_token, kv_cache_list=kv_cache_list, pos=pos)
            pos_item += 1

        return output_ids

    #todo:按温度+top_p采样一个token
    @staticmethod
    def sample(logits, temperature=0.7, top_p=0.9):
        """
        :param logits: 形状 [batch_size,vocab]
        :return: 采样结果，形状 [batch_size,1]
        """
        #温度缩放
        logits = logits / temperature
        #概率归一化
        probs = torch.softmax(logits, dim=-1)
        #概率从大到小排序
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        #累积概率
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        #找到累积概率超过top_p的位置，就是要丢弃的token
        drop = cumulative_probs > top_p
        #掩码往右平移一位，保证至少保留概率最大的那个token
        drop[:, 1:] = drop[:, :-1].clone()
        drop[:, 0] = False
        #丢弃
        sorted_probs[drop] = 0.0
        #重新归一化
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        #按概率采样
        sample_idx = torch.multinomial(sorted_probs, num_samples=1)
        #映射回原词表的下标
        return sorted_indices.gather(-1, sample_idx)

#todo:定义因果掩码
def create_mask(Q_or_K):
    #要用embedding前的二维张量
    b, s = Q_or_K.size()
    mask = torch.tril(torch.ones((s, s),device=Q_or_K.device))

    return mask


# ★★ 千万别省这个掩码：整段前向时必须传 mask=create_mask(x)，否则 kv_cache 是错的。
#
# 原因：缓存能成立，唯一的前提是「位置 j 的输出只依赖它自己和它左边」。
#   - 有因果掩码：位置 j 看不见 j+1，往序列后面追加 token 不会改变前面任何一位的输出，
#     prefill 缓存下来的 K/V 永远有效。
#   - 没有掩码（mask=None）：注意力是**双向**的，位置 j 能看见它右边所有位置。
#     16 个 token 时位置 15 的输出，和 17 个 token 时位置 15 的输出**本来就不一样**
#     （多了个第 17 个 token 要看）。缓存下来的还是旧的，于是第二层开始全错。
#
# 2026-09-20 实测（2 层 plain 模型，prefill 16 + decode 1，对比整段 17）：
#   mask=None      -> 最大误差 8.5e-02，且第 1 层的缓存连前 16 位就对不上（0.33）
#   mask=因果掩码  -> 最大误差 1.6e-06
# 这个坑很阴：不报错、不 nan，只是结果悄悄不对，而且 1 层模型看不出来
# （只比最后一个位置的输出时，最后一个位置两边都看得见全部，恰好一致）。
# 自检脚本见文件末尾 __main__，跑出来应该 < 1e-5。


if __name__ == '__main__':
    #自检：验证"逐步decode + kv_cache"和"整段前向"的结果能不能对上
    #（对不上就说明细胞状态的接力断了，或者增强后的K/V缓存得不对）
    torch.manual_seed(0)
    d_model, heads, vocab, seq_len = 64, 4, 100, 8
    model = Decoders(DecoderLayer(d_model, heads, dropout=0.0), d_model, vocab, dropout=0.0)
    model.eval()
    #随机造一条序列
    x = torch.randint(0, vocab, (1, seq_len))
    #看一眼初始的合并系数--sigmoid(0)=0.5，两条流一开始混得均匀
    layer0 = model.layers[0]
    print(f"初始σ  注意力:{torch.sigmoid(layer0.sigma_attn).item():.3f}"
          f"  前馈:{torch.sigmoid(layer0.sigma_ffn).item():.3f}"
          f"  收窄:{torch.sigmoid(model.sigma_out).item():.3f}")
    #看一眼两条流有没有分化--余弦相似度一路涨到接近1就说明双流白做了（流塌缩）
    with torch.no_grad():
        a = model.branch0(model.embedding(x))
        b = model.branch1(model.embedding(x))
        for idx, layer in enumerate(model.layers):
            a, b, _ = layer(a, b, mask=create_mask(x))
            cos = torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=-1).mean()
            print(f"  第{idx + 1}层后 两条流的余弦相似度: {cos.item():.4f}")
    with torch.no_grad():
        #整段前向
        full, _ = model(x, mask=create_mask(x))
        #自回归：先prefill前半段，再一个token一个token地decode
        half = seq_len // 2
        out, kv_cache_list = model(x[:, :half], mask=create_mask(x[:, :half]))
        step_logits = [out[:, -1, :]]
        for i in range(half, seq_len):
            pos = torch.LongTensor([[i]])
            out, kv_cache_list = model(x[:, i:i + 1], kv_cache_list=kv_cache_list, pos=pos)
            step_logits.append(out[:, -1, :])
        step_logits = torch.cat(step_logits, dim=0)
    #整段前向在位置 half-1 .. seq_len-1 的输出，应该和逐步decode的结果完全对上
    diff = (full[0, half - 1:] - step_logits).abs().max().item()
    print(f"逐步decode 与 整段前向 的最大误差: {diff:.3e}")
    print("一致，kv_cache 正确" if diff < 1e-4 else "不一致，kv_cache 里的复习状态接错了")
