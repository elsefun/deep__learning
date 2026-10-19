import os
# 镜像、缓存路径必须写在transformers导入之前
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = r"F:\deep learning__venv\NLP\lianshuo\hf_cache"

from transformers import AutoTokenizer, PreTrainedTokenizerFast

# ★ 和 train_model.py 同一套写法：路径锚在「脚本自己所在的目录」，不锚在「你在哪敲的命令」。
#   改装前是相对路径：从 NLP/lianshuo 启动能找到，从项目根启动就找不到，
#   transformers 会把它当成 HuggingFace 仓库名去联网，然后报
#   "Repo id must use alphanumeric chars ..."。锚到 __file__ 之后，从哪启动都一样。
HERE = os.path.dirname(os.path.abspath(__file__))

# 分词器目录名。以前叫 qwen2‑1.5b‑base，里面那两个横杠是 U+2011（不换行连字符），
# 不是键盘上的 ASCII '-'。后果：GBK 控制台里 print 这个名字直接 UnicodeEncodeError，
# 而且抄写时肉眼分不出、手打必错。2026-09-16 已把目录改名成纯 ASCII，这里跟着改。
QWEN_TOKENIZER_DIR = 'qwen2-1.5b-base'

def get_qw_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(HERE, QWEN_TOKENIZER_DIR),
        trust_remote_code=False
    )
    # real_vocab_size = len(tokenizer)
    # print("词表总数量：", real_vocab_size)
    # print("eos_token:", tokenizer.eos_token)
    # print("eos_token_id:", tokenizer.eos_token_id)
    return tokenizer

# Yi-6B 分词器（MiniMind 官方推荐列表里的一个）。为什么换掉 Qwen2，实测数据（3000 篇、82 万字符）：
#
#   词表          大小       token 数    字符/token   相对 Qwen2      嵌入参数
#   Qwen2       151,646     496,657       1.65        1.00x         77.6 M
#   Yi-6B        63,994     496,295       1.65        1.00x         32.8 M
#
# ★ 关键：Yi 用不到一半的词表，达到了**完全相同**的压缩率 —— 也就是 Qwen2 那多出来的
#   8.8 万个词，在这份语料上一点压缩优势都没有，纯粹白占显存。
#   嵌入参数少 44.8 M，算上 fp32 参数/梯度/Adam m,v 四份，直接省下 0.67 GB；
#   再加上输出头 logits 张量从 155.3M 个数降到 65.5M，合计省 1.75 GB（实测 3.94G -> 2.19G）。
#
# 为什么不用 ChatGLM3：它压缩率略好（0.98x），但仓库里**没有 tokenizer.json**，
#   只有 tokenizer.model + tokenization_chatglm.py 自定义代码，必须开
#   trust_remote_code=True —— 为了 2% 的压缩率放弃安全边界，不划算。
#
# 为什么不用自训的 my_wiki_vocab：那份是 32k，压缩率只有 1.42 字符/token，
#   token 要膨胀 1.17 倍，等于白扔 17% 的算力，省下的显存还不够补这个亏。
YI_TOKENIZER_DIR = 'yi-tokenizer'


def get_tokenizer():
    """Yi 分词器。接口和 get_qw_tokenizer() 完全一样，调用处不用改。

    走 tokenizer.json 而不是 tokenizer.model：前者由 tokenizers 库直接读，
    不需要 sentencepiece，也不碰 trust_remote_code。

    ★★ bos/eos 必须用 Yi 官方的 '<|startoftext|>' / '<|endoftext|>'，
       **不能**写成 '<s>' / '</s>'。2026-09-20 实测踩过：
       tokenizer.json 的 model.vocab 有 63992 条、id 上界 63999，而 id
       3/4/5/9/10/11/12/13 是空的。传一个**原本不存在**的特殊符名字时，
       HF 会把它分配到"下一个空位"，直接撞在**已经被占用**的 id 上：

           写法 A（错的）bos='<s>' eos='</s>'
               -> id 63992 = '<s>'  但 63992 本来是 'י'（希伯来字母）
               -> id 63993 = '</s>' 但 63993 本来是 '蚝'（汉字，生蚝的蚝）
               后果：'蚝' encode 出来是 63993，decode 回去变成 '</s>'。
                     eos_token_id 也成了 63993 —— 语料里每个"蚝"都被当成
                     文档结束符，会误触 EOS 复位细胞状态。实测 train 里
                     多出约 899 个假 EOS。

           写法 B（对的）bos='<|startoftext|>' eos='<|endoftext|>'
               -> 这两个本来就在 added_tokens 里（id 1 / id 2），HF 直接复用，
                  不新增、不覆盖。eos_token_id = 2，'蚝' 编码正常。

       两种写法 len() 和 max_id 都一样（63992 / 63999），**只有查表看
       '蚝' 编出来的 id 才能分辨**，所以别只看数字就以为没问题。

    官方取值见 HF 快照里的 tokenizer_config.json：
        bos_token='<|startoftext|>'  eos_token='<|endoftext|>'
        unk_token='<unk>'  pad_token='<unk>'
        add_bos_token=False  add_eos_token=False
    """
    return PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(HERE, YI_TOKENIZER_DIR, 'tokenizer.json'),
        unk_token='<unk>',
        bos_token='<|startoftext|>',
        eos_token='<|endoftext|>',
    )


def get_vocab_size(tokenizer):
    """分词器真正需要的词表大小 = 最大 token id + 1。

    ★★ 别用 len(tokenizer) ！2026-09-20 训练当场炸 CUDA device-side assert 就是
       这个原因，写下来免得再踩：

       Yi 分词器：len(tokenizer) = 63994，但 get_vocab() 的 max id = **63999**。
       因为特殊符 <s>/</s> 插在 id 63992 / 63993 上，把最后 6 个普通 token
       挤到了 63994~63999：

           id 63991: '茬'      id 63992: '<s>'     id 63993: '</s>'
           id 63994: 'Ä'       id 63995: '涟'      ... id 63999: '陨'

       len() 数的是「条目个数」（63994 个），不是「id 上界」（63999）。
       所以 nn.Embedding(63994) 只有 0~63993 行，喂进 id 63994 就越界。

       症状很坑：报的是 CUDA device-side assert，而且是**异步**报的，堆栈指向
       后面某个无关的 kernel，看不出是 Embedding 越界。数据本身完全没问题
       （train 里有 4443 个 id 落在 63994~63999），所以**不用重新打包**，
       只是模型得建够大。

    同理，别用 tokenizer.vocab_size —— 那是 63992，不含特殊符，更小。
    """
    return max(tokenizer.get_vocab().values()) + 1


if __name__ == "__main__":
    get_qw_tokenizer()