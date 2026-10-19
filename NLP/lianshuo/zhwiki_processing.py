import json
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import tokenizers
from tokenizers import ByteLevelBPETokenizer
from Qwen_vocab import *
import numpy as np

tokenizer = get_qw_tokenizer()

# file_path = r"./data/pretrain_t2t_mini.jsonl"#1270238
file_path = r"./data/pretrain_t2t.jsonl"#8468827
# 清洗维基引用标记 [1][2]
pattern = re.compile(r"\[\d+\]")

# 只取text，不要title，拼成一整条超长字符串
huge_context = ""
huge_id = []
i=0
with open(file_path, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        i+=1
#         if idx % 1000 == 0:
#             print(f"正在处理第 {idx} 篇")
#
#         line = line.strip()
#         if not line:
#             continue
#         data = json.loads(line)
#         # 只拿text正文，词条之间双换行隔开，**不要title**
#         piece = data["text"] + "\n\n"
#         piece = pattern.sub("", piece)
#         #piece直接分词处理
#         piece_id = tokenizer.encode(
#                 piece,
#                 add_special_tokens=False,
#                 truncation=True,
#                 max_length=32760
#             )
#         # 在末尾加上结束符
#         piece_id.append(tokenizer.eos_token_id)
#         #长文本植入
#         huge_context += piece
#         #长tokens植入
#         huge_id.extend(piece_id)
#         #在末尾加上结束符
#         # huge_context += "<|endoftext|>"
#         # print(piece)
#         # print(len(piece))
#         # print(piece_id)
#         # print(len(piece_id))
#
#         # =========调试：先只读前2000条，防止内存爆炸，正式训练注释掉=========
#         if idx ==0:
#             break
#
# print(f"总字符长度：{len(huge_context)}")
# print(f"总token长度：{len(huge_id)}")
# print(huge_context)
# print(huge_id)
print(i)

# print(huge_context[:600])

#把刚才拼接好的huge_context保存到本地
# with open("./data/wiki_total.txt","w",encoding="utf-8") as f:
#     f.write(huge_context)

# with open("./data/wiki_test_total.txt","w",encoding="utf-8") as f:
#     f.write(huge_context)

# huge_id 是python list[int]
# arr = np.array(huge_id, dtype=np.int64)
# np.save("./data/wiki_tokens.npy", arr)
# print(f"numpy数组形状: {arr.shape}")

# arr = np.array(huge_id, dtype=np.int64)
# np.save("./data/wiki_test_tokens.npy", arr)
# print(f"numpy数组形状: {arr.shape}")

# # 初始化BPE分词器
# tokenizer = ByteLevelBPETokenizer()
#
# # 基于wiki_total.txt训练词库
# tokenizer.train(
#     files=["./data/wiki_total.txt"],
#     vocab_size=32000,    # 主流大模型词表大小，32k
#     min_frequency=2,     # 至少出现2次才进入词表
#     special_tokens=["<s>","</s>","<pad>","<unk>"]
# )
#
# # 保存词库到文件夹，生成 vocab.json、merges.txt
# tokenizer.save_model('my_wiki_vocab')
