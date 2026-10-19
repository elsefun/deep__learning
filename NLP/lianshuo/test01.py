import pptx


# from lianshou import *
# import torch

# x=torch.tensor([[1,2,3]])
# d_model=768
# model = DecoderLayer(d_model=d_model,heads=8,)
# models = Decoders(model, d_model,1000,1000)
# output,_ = models(x,mask=None)
# print(output.shape)

def twoSum(nums: list[int], target: int) -> list[int]:
    # h = []
    k = [i for i, n in enumerate(nums) if n <= target]
    print("k:",k)
    k_n = [n for i, n in enumerate(nums) if n <= target]
    print("k_n:",k_n)
    k_n_need = [target - n for n in k_n]
    print("k_n_need:",k_n_need)
    # [3,2,4,4,1,5]
    # [3,4,2,2,5,1]
    for need in range(len(k_n_need)):
        print("need:",need)
        k_n2 = k_n[:need] + k_n[(need + 1):]
        print(k_n2)
        if k_n_need[need] in k_n2:
            need_2 = [i for i,v in enumerate(k_n) if v == k_n_need[need]]
            print("need_2:",need_2)
            if need != need_2[0]:
                return [k[need], k[need_2[0]]]
            else:
                return [k[need], k[need_2[1]]]



def removeDuplicates(nums: list[int]) -> int:
    k = list(set(nums))
    n = len(k)
    nums[:n] = k
    return n

def groupAnagrams( strs: list[str]) -> list[list[str]]:
    if not strs:
        return [[""]]

    my_strs = []

    def get_str(strs):
        # global my_strs
        my_str = []
        n = strs[0]
        print("n:",n)
        my_str.append(strs[0])
        print("my_str:",my_str)
        ns = [i for i in n]
        print("ns:",ns)
        for i in range(len(strs)):
            if i == 0:
                continue
            print("i:",i)
            for j in strs[i]:
                print("j:",j)
                if j not in ns:
                    break
                if j == strs[i][-1]:
                    my_str.append(strs[i])
                    print("my_str:",my_str)
        my_strs.append(my_str)
        print("my_strs:",my_strs)
        strs = [z for z in strs if z not in my_str]
        print("strs:",strs)
        if strs:
            get_str(strs)
        # else:
        #     return my_strs
    need = get_str(strs)
    # print("need:",need)
    return my_strs


def twoSum2(numbers: list[int], target: int) -> list[int]:
    k = {}
    # numbers = list(set(numbers))
    for j in range(len(numbers)):
        if not k:
            k[j] = numbers[j]
        for i in k:
            if numbers[j] == k[i]:
                continue
            if target - numbers[j] != k[i]:
                k[j] = numbers[j]
            else:
                return [i+1, j+1]
    return []




if __name__ == '__main__':
    # print(twoSum( [3, 3], 6))

    # print(removeDuplicates(nums=[1,1,2]))

    # print(groupAnagrams(["eat","tea","tan","ate","nat","bat"]))

    print(twoSum2([2,7,11,15],9))