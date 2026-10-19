'''

'''
import math

import torch
import torch.nn as nn
import copy





#todo:定义克隆方法
def clone(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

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

#todo:定义注意层
class MultiAttention(nn.Module):
    #初始化函数
    def __init__(self, d_model, heads=8, dropout=0.1):
        """
        :param d_model: 模型的维度
        :param heads: 头数
        :param dropout: dropout概率
        """
        # 调用父类的初始化函数
        super(MultiAttention, self).__init__()
        # 私有变量
        self.d_model = d_model
        self.heads = heads
        self.dropout = dropout
        self.d_k = d_model // heads
        # 定义QKV线性层
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)  # 输出线性层
        # 定义dropout
        self.dropout = nn.Dropout(dropout)
        #定义Rope
        self.Rope = Rope(d_model, heads)
    #前向传播函数
    def forward(self, Q, K, V, mask=None,kv_cache=None,pos=None):
        """

        :param Q:   输入形状 [batch_size,seq_len,d_model]
        :param K:
        :param V:
        :param mask:
        :return:
        """
        b,l,d = Q.shape
        #判断d_model能否整除heads
        assert d % self.heads == 0, "d_model must be divisible by heads"
        #计算QKV--[batch_size,seq_len,d_model]
        Q ,K ,V= self.W_Q(Q),self.W_K(K),self.W_V(V)
        #展开多头--[batch_size,heads,seq_len,d_k]
        Q = Q.view(b,l,self.heads,self.d_k).transpose(1,2)
        K = K.view(b,l,self.heads,self.d_k).transpose(1,2)
        V = V.view(b,l,self.heads,self.d_k).transpose(1,2)
        #QK位置编码
        Q = self.Rope(Q,pos)
        K = self.Rope(K,pos)
        #判断有无kv_cache
        if kv_cache is not None:
            K = torch.cat([kv_cache[0], K], dim=2)
            V = torch.cat([kv_cache[1], V], dim=2)
            kv_cache = [K, V]
        #计算注意力得分--[batch_size,heads,seq_len,seq_len]
        score = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_k)
        if mask is not None:  # mask is not None ,prefill阶段
            mask = (1-mask)*-1e9
            mask = mask.unsqueeze(0).unsqueeze(0)
            score = score + mask
        #softmax
        score = torch.softmax(score, dim=-1)
        #V权重求和
        V_get = torch.matmul(score, V)
        #转换形状
        V_get = V_get.transpose(1,2).contiguous().view(b,l,d)
        #输出线性层
        return self.dropout(self.W_O(V_get)), kv_cache

#todo:定义前馈网络层
class FeedForward(nn.Module):
    #初始化函数
    def __init__(self, d_model, d_ff1=1024, d_ff2=2048, dropout=0.1):
        """

        :param d_model:
        :param d_ff:
        :param dropout:
        """
        super(FeedForward, self).__init__()
        #私有变量
        self.d_model = d_model

        # 定义线性层
        self.W_1 = nn.Linear(d_model, d_ff1)
        self.W_2 = nn.Linear(d_ff1, d_ff2)
        self.W_3 = nn.Linear(d_ff2, d_model)
        # 定义dropout
        self.dropout = nn.Dropout(dropout)

        self.activation = nn.GELU()
    #前向传播函数
    def forward(self, input):
        x = self.W_1(input)
        x = self.activation(x)
        x = self.W_2(x)
        x = self.activation(x)
        x = self.W_3(x)

        return self.dropout(x)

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
        #定义线性层
        # self.a_2 = nn.Linear(d_model, d_model)
        # #定义线性层
        # #self.b_2 = nn.Linear(d_model, d_model)
        # #定义归一化
        # self.layer_norm = nn.LayerNorm(d_model, epsilon)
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

#todo:定义单个解码器
class DecoderLayer(nn.Module):
    #初始化函数

    def __init__(self, d_model, heads, dropout=0.1):
        """
        :param d_model: 模型的维度
        :param heads: 头数
        :param dropout: dropout概率
        """
        super(DecoderLayer, self).__init__()
        #私有变量
        self.d_model = d_model
        self.heads = heads
        self.dropout = dropout
        #定义注意力层
        self.MA = MultiAttention(self.d_model, self.heads, self.dropout)
        #定义前馈网络层
        self.FF = FeedForward(self.d_model, d_ff1=1024, d_ff2=2048, dropout=self.dropout)
        #定义LayerNorm层
        self.LN01 = LayerNorm(self.d_model)
        self.LN02 = LayerNorm(self.d_model)
    #前向传播函数
    def forward(self, input, mask=None, kv_cache=None,pos=None):
        """

        :param input: 输入形状 [batch_size,seq_len,d_model]，词嵌入的输出
        :param mask:
        :param kv_cache:
        :param pos:
        :return:
        """
        b, l, d = input.shape
        #经过LayerNorm层
        LN_out = self.LN01(input)
        #经过注意力层
        MA_out,kv_cache = self.MA(LN_out, LN_out, LN_out, mask, kv_cache, pos)
        #残差连接
        MA_out = MA_out + input
        #经过LayerNorm层
        LN_out = self.LN02(MA_out)
        #经过前馈网络层
        FF_out = self.FF(LN_out)
        #残差连接
        FF_out = FF_out + MA_out

        return FF_out, kv_cache

#todo:定义decoder_only结构
class Decoders(nn.Module):
    #初始化函数
    def __init__(self, decoder_layer, d_model, vocab, dropout=0.1):
        """
        :param d_model: 模型的维度
        :param vocab: 词典的大小
        :param output_size: 输出的维度
        :param dropout: dropout概率
        """

        super(Decoders, self).__init__()
        #克隆解码器
        self.layers = clone(decoder_layer, 6)
        #定义词嵌入层
        self.embedding = Embeddings(d_model, vocab)
        #定义输出线性层
        self.output = nn.Linear(d_model, vocab)
        #定义LN
        self.ln = LayerNorm(d_model)
        #随机失活
        self.dropout = nn.Dropout(dropout)

    #前向传播函数
    def forward(self, input, mask=None, kv_cache_list=None,pos=None):
        """

        :param input: 输入形状 [batch_size,seq_len,d_model]，词嵌入的输出
        :param mask:
        :param kv_cache:
        :param pos:
        :return:
        """
        b, l = input.shape
        #词嵌入层计算
        x = self.embedding(input)
        new_kv_cache_list = []
        #经过解码器
        for idx,decoder in enumerate(self.layers):
            #获取kv_cache
            kv_cache = kv_cache_list[idx] if kv_cache_list is not None else None
            #每一层编码器计算
            x,kv_cache = decoder(x, mask, kv_cache, pos)
            #保存新的kv_cache
            new_kv_cache_list.append(kv_cache)

        x = self.ln(x)
        x = self.dropout(x)
        x = self.output(x)

        return x, new_kv_cache_list






























